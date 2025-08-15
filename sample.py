import torch
import argparse
from models.latent_diffusion import ConditionalLatentDiffusion
from torchvision.utils import save_image

parser = argparse.ArgumentParser()
parser.add_argument('--prompt', type=str, default="A beautiful landscape")
args = parser.parse_args()

model = ConditionalLatentDiffusion(maetok_path='checkpoints/maetok_pretrained.pth')
model.load_state_dict(torch.load('checkpoints/diffusion_trained.pth'))
model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

images = model.sample([args.prompt])
save_image(images, 'generated_image.png')
print("Image saved to generated_image.png")