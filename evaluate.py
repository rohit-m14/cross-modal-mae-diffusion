import torch
from cleanfid import fid
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from models.latent_diffusion import ConditionalLatentDiffusion
from data.prepare_coco import get_dataloader

# Load model
model = ConditionalLatentDiffusion(maetok_path='checkpoints/maetok_pretrained.pth')
model.load_state_dict(torch.load('checkpoints/diffusion_trained.pth'))
model.eval()

# Generation Metrics (FID/IS)
# Assume real_images_dir and gen_images_dir prepared
fid_score = fid.compute_fid('real_images_dir', 'gen_images_dir')
print(f"FID: {fid_score}")

# Diversity (LPIPS)
lpips = LearnedPerceptualImagePatchSimilarity(net_type='vgg')
# Generate samples and compute
samples = model.sample(["prompt"] * 10)
diversity = lpips(samples[0:5], samples[5:10])
print(f"LPIPS Diversity: {diversity}")

# Downstream: Classification accuracy
# Use latents for linear probe on COCO classes (implement as needed)