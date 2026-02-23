from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.cuda.amp import custom_bwd, custom_fwd
from torch.nn import functional as nnf

try:
    from diffusers import DiffusionPipeline
except ImportError as exc:  # pragma: no cover - runtime dependency hint
    raise ImportError(
        "diffusers is required for SDS optimization. "
        "Install `diffusers transformers accelerate` first."
    ) from exc


# =============================================
# ===== Helper function for SDS gradients =====
# =============================================
class SpecifyGradient(torch.autograd.Function):
    @staticmethod
    @custom_fwd
    def forward(ctx, input_tensor, gt_grad):
        ctx.save_for_backward(gt_grad)
        # Return a dummy tensor so AMP can inject its scale factor in backward.
        return torch.ones([1], device=input_tensor.device, dtype=input_tensor.dtype)

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_scale):
        (gt_grad,) = ctx.saved_tensors
        gt_grad = gt_grad * grad_scale
        return gt_grad, None


@dataclass
class SDSConfig:
    model_name: str = "runwayml/stable-diffusion-v1-5"
    caption: str = "a zebra horse"
    negative_prompt: str = ""
    timesteps: int = 1000
    guidance_scale: float = 50.0
    sds_timestep_low: int = 50
    sds_timestep_high: int = 950
    use_xformers: bool = False
    del_text_encoders: bool = False


# ========================================================
# ===== Basic class to extend with SDS loss variants =====
# ========================================================
class SDSLossBase(nn.Module):
    _global_pipe = None

    def __init__(self, cfg: SDSConfig, device, reuse_pipe=True):
        super().__init__()

        self.cfg = cfg
        self.device = device

        self.maybe_init_pipe(reuse_pipe)

        self.alphas = self.pipe.scheduler.alphas_cumprod.to(self.device)

        if cfg.use_xformers:
            self.pipe.enable_xformers_memory_efficient_attention()

        self.text_embeddings = self.embed_text(self.cfg.caption, self.cfg.negative_prompt)

        if self.cfg.del_text_encoders:
            del self.pipe.tokenizer
            del self.pipe.text_encoder

    def maybe_init_pipe(self, reuse_pipe: bool):
        if reuse_pipe:
            if SDSLossBase._global_pipe is None:
                SDSLossBase._global_pipe = DiffusionPipeline.from_pretrained(
                    self.cfg.model_name,
                    torch_dtype=torch.float16,
                    variant="fp16",
                )
                SDSLossBase._global_pipe = SDSLossBase._global_pipe.to(self.device)
            self.pipe = SDSLossBase._global_pipe
        else:
            self.pipe = DiffusionPipeline.from_pretrained(
                self.cfg.model_name,
                torch_dtype=torch.float16,
                variant="fp16",
            )
            self.pipe = self.pipe.to(self.device)

    def embed_text(self, caption: str, negative_prompt: str = ""):
        text_input = self.pipe.tokenizer(
            caption,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        uncond_input = self.pipe.tokenizer(
            [negative_prompt],
            padding="max_length",
            max_length=text_input.input_ids.shape[-1],
            truncation=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            text_embeddings = self.pipe.text_encoder(text_input.input_ids.to(self.device))[0]
            uncond_embeddings = self.pipe.text_encoder(uncond_input.input_ids.to(self.device))[0]

        return torch.cat([uncond_embeddings, text_embeddings])

    def prepare_latents(self, x_aug):
        # Rendered image should be in [0, 1]. SD VAE encoder expects [-1, 1].
        x = x_aug * 2.0 - 1.0

        with torch.cuda.amp.autocast(enabled=(self.device.type == "cuda")):
            init_latent_z = self.pipe.vae.encode(x).latent_dist.sample()

        latent_z = self.pipe.vae.config.scaling_factor * init_latent_z
        return latent_z

    def add_noise_to_latents(self, latent_z, timestep, return_noise=True, eps=None):
        if eps is None:
            eps = torch.randn_like(latent_z)

        noised_latent_zt = self.pipe.scheduler.add_noise(latent_z, eps, timestep)

        if return_noise:
            return noised_latent_zt, eps

        return noised_latent_zt

    # Overload this if inheriting for variants such as VSD.
    def get_sds_eps_to_subtract(self, eps_orig, z_in, timestep_in):
        return eps_orig

    def drop_nans(self, grads):
        assert torch.isfinite(grads).all()
        return torch.nan_to_num(grads.detach().float(), 0.0, 0.0, 0.0)

    def get_grad_weights(self, timestep):
        return (1 - self.alphas[timestep]).view(-1, 1, 1, 1)

    def sds_grads(self, latent_z, **sds_kwargs):
        with torch.no_grad():
            max_t = min(
                self.cfg.sds_timestep_high,
                self.cfg.timesteps - 1,
                self.alphas.shape[0] - 1,
            )
            if max_t <= self.cfg.sds_timestep_low:
                raise ValueError(
                    f"Invalid SDS timestep range: low={self.cfg.sds_timestep_low}, high={max_t}."
                )

            timestep = torch.randint(
                low=self.cfg.sds_timestep_low,
                high=max_t,
                size=(latent_z.shape[0],),
                device=self.device,
                dtype=torch.long,
            )

            noised_latent_zt, eps = self.add_noise_to_latents(latent_z, timestep, return_noise=True)

            z_in = torch.cat([noised_latent_zt] * 2)
            timestep_in = torch.cat([timestep] * 2)

            text_embeddings = self.text_embeddings.repeat_interleave(latent_z.shape[0], dim=0)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                eps_t_uncond, eps_t = self.pipe.unet(
                    z_in,
                    timestep_in,
                    encoder_hidden_states=text_embeddings,
                ).sample.float().chunk(2)

            eps_t = eps_t_uncond + self.cfg.guidance_scale * (eps_t - eps_t_uncond)

            eps_to_subtract = self.get_sds_eps_to_subtract(eps, z_in, timestep_in, **sds_kwargs)
            w = self.get_grad_weights(timestep)
            grad_z = w * (eps_t - eps_to_subtract)
            grad_z = self.drop_nans(grad_z)

        return grad_z


# ======================================
# =========== Image SDS loss ===========
# ======================================
class SDSImageLoss(SDSLossBase):
    def __init__(self, cfg: SDSConfig, device, reuse_pipe=True):
        super().__init__(cfg, device, reuse_pipe=reuse_pipe)

    def forward(self, x_aug, grad_scale=1.0):
        latent_z = self.prepare_latents(x_aug)
        grad_z = grad_scale * self.sds_grads(latent_z)

        # Equivalent to SpecifyGradient.apply(latent_z, grad_z), easier to monitor.
        targets = (latent_z - grad_z).detach()
        sds_loss = 0.5 * nnf.mse_loss(latent_z.float(), targets, reduction="sum") / latent_z.shape[0]

        return sds_loss
