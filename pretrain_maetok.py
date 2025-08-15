import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from yaml import safe_load
from models.maetok import MAETok
from data.prepare_coco import get_dataloader

config = safe_load(open('configs/maetok_pretrain.yaml'))
model = MAETok(**config['model'])
optimizer = optim.AdamW(model.parameters(), lr=config['training']['lr'])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

dataloader = get_dataloader(batch_size=config['training']['batch_size'])

for epoch in range(config['training']['epochs']):
    total_loss = 0
    for images, texts in dataloader:
        images = images.to(device)
        _, _, loss = model(images, texts)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    print(f"Epoch {epoch}: Loss {total_loss / len(dataloader)}")

torch.save(model.state_dict(), 'checkpoints/maetok_pretrained.pth')