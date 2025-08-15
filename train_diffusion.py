import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from yaml import safe_load
from models.latent_diffusion import ConditionalLatentDiffusion
from data.prepare_coco import get_dataloader

config = safe_load(open('configs/diffusion_train.yaml'))
model = ConditionalLatentDiffusion(**config['model'], maetok_path='checkpoints/maetok_pretrained.pth')
optimizer = optim.AdamW(model.parameters(), lr=config['training']['lr'])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

dataloader = get_dataloader(batch_size=config['training']['batch_size'])

for epoch in range(config['training']['epochs']):
    total_loss = 0
    for images, texts in dataloader:
        images, texts = images.to(device), texts
        with torch.no_grad():
            latents = model.maetok.encode(images, texts)
        timesteps = torch.randint(0, config['training']['num_steps'], (images.size(0),), device=device)
        text_embeds = model.text_encoder(model.text_tokenizer(texts, padding=True, return_tensors="pt").input_ids.to(device))[0]
        pred = model(latents, timesteps, text_embeds)
        # Diffusion loss (simplified MSE on noise)
        noise = torch.randn_like(latents)
        noisy_latents = model.scheduler.add_noise(latents, noise, timesteps)
        loss = torch.nn.functional.mse_loss(pred, noise)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    print(f"Epoch {epoch}: Loss {total_loss / len(dataloader)}")

torch.save(model.state_dict(), 'checkpoints/diffusion_trained.pth')