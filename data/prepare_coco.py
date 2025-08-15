import os
from datasets import load_dataset
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

class COCODataset(Dataset):
    def __init__(self, split='train', transform=None):
        self.dataset = load_dataset('merve/coco', split=split)
        self.transform = transform or transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = self.transform(item['image'])
        text = item['captions'][0] if item['captions'] else ""  # First caption or empty
        return image, text

def get_dataloader(split='train', batch_size=64):
    return DataLoader(COCODataset(split), batch_size=batch_size, shuffle=True)

if __name__ == "__main__":
    # Test download
    dl = get_dataloader()
    print("Dataset ready.")