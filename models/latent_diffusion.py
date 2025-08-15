import torch
from diffusers import UNet2DConditionModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from .maetok import MAETok

class ConditionalLatentDiffusion(nn.Module):
    def __init__(self, latent_dim=768, maetok_path=None):
        super().__init__()
        self.latent_dim = latent_dim
        self.maetok = MAETok(latent_dim=latent_dim)
        if maetok_path:
            self.maetok.load_state_dict(torch.load(maetok_path))
        self.maetok.eval()

        self.text_tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
        self.text_encoder = CLIPTextModel.from_pretrained('openai/clip-vit-base-patch32')

        channels = latent_dim // 64  # Downscale for UNet efficiency
        self.unet = UNet2DConditionModel(
            sample_size=14,  # sqrt(num_patches) ~14 for 196 patches
            in_channels=channels,
            out_channels=channels,
            layers_per_block=2,
            block_out_channels=(128, 256, 512, 1024),
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        )

        self.scheduler = DDPMScheduler(num_train_timesteps=1000)

    def forward(self, latents, timesteps, text_embeds):
        # latents: b, num_patches + text, latent_dim -> reshape to image-like for UNet
        latents = rearrange(latents, 'b n d -> b d (h w)', h=14, w=14)  # Assume sqrt(n)=14 for simplicity
        pred = self.unet(latents, timesteps, encoder_hidden_states=text_embeds).sample
        return pred

    def sample(self, prompts, num_steps=50, guidance_scale=7.5):
        batch_size = len(prompts)
        text_inputs = self.text_tokenizer(prompts, padding=True, return_tensors="pt")
        text_embeds = self.text_encoder(text_inputs.input_ids)[0]

        # Start from noise
        latents = torch.randn((batch_size, 196 + 77, self.latent_dim))  # Approx patches + text
        latents = rearrange(latents, 'b n d -> b d (h w)', h=14, w=14)

        self.scheduler.set_timesteps(num_steps)
        for t in self.scheduler.timesteps:
            noise_pred = self.unet(latents, t, encoder_hidden_states=text_embeds).sample
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        latents = rearrange(latents, 'b d (h w) -> b (h w) d', h=14, w=14)
        images = self.maetok.decode(latents)
        return images