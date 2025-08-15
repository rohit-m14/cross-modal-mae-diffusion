import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer
from transformers import BertTokenizer, BertModel
from einops import rearrange
import torch.nn.functional as F

class MAETok(nn.Module):
    def __init__(self, img_size=224, patch_size=16, latent_dim=768, mask_ratio=0.75, text_mask_ratio=0.75):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.latent_dim = latent_dim
        self.mask_ratio = mask_ratio
        self.text_mask_ratio = text_mask_ratio

        # Encoder and Decoder
        self.encoder = VisionTransformer(img_size=img_size, patch_size=patch_size, embed_dim=latent_dim, depth=12, num_heads=12)
        self.decoder = VisionTransformer(img_size=img_size, patch_size=patch_size, embed_dim=latent_dim, depth=8, num_heads=12)

        # Patch and Pixel Projections
        self.to_patch_embedding = nn.Linear(3 * patch_size**2, latent_dim)
        self.to_pixel = nn.Linear(latent_dim, 3 * patch_size**2)

        # Text Embedder
        self.text_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.text_embedder = BertModel.from_pretrained('bert-base-uncased').embeddings
        self.text_proj = nn.Linear(768, latent_dim)  # BERT dim to latent_dim

        # DINOv2 for Auxiliary Loss
        self.dino_v2 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        self.aux_dino_head = nn.Linear(latent_dim, 768)  # DINOv2 output dim

    def forward(self, images, texts):
        # Image to Patches
        patches = rearrange(images, 'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=self.patch_size, p2=self.patch_size)
        img_embeds = self.to_patch_embedding(patches)  # b, num_patches, latent_dim

        # Text to Embeds
        text_inputs = self.text_tokenizer(texts, return_tensors='pt', padding=True, truncation=True, max_length=77)
        text_embeds = self.text_proj(self.text_embedder(input_ids=text_inputs['input_ids']))

        # Joint Embeds
        joint_embeds = torch.cat((img_embeds, text_embeds), dim=1)  # b, num_patches + text_len, latent_dim
        num_joint = joint_embeds.shape[1]
        num_text = num_joint - self.num_patches

        # Masking
        num_mask_img = int(self.mask_ratio * self.num_patches)
        num_mask_text = int(self.text_mask_ratio * num_text)
        mask_idx = torch.randperm(num_joint)[:num_mask_img + num_mask_text]
        visible_idx = torch.tensor([i for i in range(num_joint) if i not in mask_idx])

        visible_embeds = joint_embeds[:, visible_idx]

        # Encoder
        encoded = self.encoder(visible_embeds)

        # Decoder Input: Restore positions with mask tokens
        mask_tokens = nn.Parameter(torch.zeros(1, 1, self.latent_dim)).to(joint_embeds.device).expand(images.size(0), len(mask_idx), -1)
        decoder_input = torch.zeros_like(joint_embeds)
        decoder_input[:, visible_idx] = encoded
        decoder_input[:, mask_idx] = mask_tokens
        decoded = self.decoder(decoder_input)

        # Reconstructions
        recon_img_embeds = decoded[:, :self.num_patches]
        recon_img = self.to_pixel(recon_img_embeds)
        recon_img = rearrange(recon_img, 'b n (p1 p2 c) -> b c (h p1) (w p2)', h=self.img_size//self.patch_size, p1=self.patch_size, p2=self.patch_size, c=3)

        recon_text = decoded[:, self.num_patches:]  # Could project back to vocab if needed

        # Losses
        recon_loss_img = F.mse_loss(recon_img, images)
        recon_loss_text = F.mse_loss(recon_text, text_embeds)  # MSE for simplicity; use CE if tokenized

        # Auxiliary DINOv2 Loss
        with torch.no_grad():
            dino_feats = self.dino_v2(images)
        aux_loss = F.mse_loss(self.aux_dino_head(encoded.mean(dim=1)), dino_feats)

        total_loss = recon_loss_img + recon_loss_text + aux_loss

        return recon_img, recon_text, total_loss

    def encode(self, images, texts):
        # For latent extraction in diffusion
        patches = rearrange(images, 'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=self.patch_size, p2=self.patch_size)
        img_embeds = self.to_patch_embedding(patches)
        text_inputs = self.text_tokenizer(texts, return_tensors='pt', padding=True, truncation=True, max_length=77)
        text_embeds = self.text_proj(self.text_embedder(input_ids=text_inputs['input_ids']))
        joint_embeds = torch.cat((img_embeds, text_embeds), dim=1)
        return self.encoder(joint_embeds)

    def decode(self, latents):
        decoded = self.decoder(latents)
        recon_img_embeds = decoded[:, :self.num_patches]
        recon_img = self.to_pixel(recon_img_embeds)
        recon_img = rearrange(recon_img, 'b n (p1 p2 c) -> b c (h p1) (w p2)', h=self.img_size//self.patch_size, p1=self.patch_size, p2=self.patch_size, c=3)
        return recon_img