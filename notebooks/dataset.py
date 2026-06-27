import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class ChestXrayDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.classes = ['NORMAL', 'PNEUMONIA']
        
        # Collect all image paths and labels
        self.images = []
        self.labels = []
        
        for label_idx, cls in enumerate(self.classes):
            cls_folder = os.path.join(data_dir, cls)
            for img_file in os.listdir(cls_folder):
                if img_file.endswith(('.jpeg', '.jpg', '.png')):
                    self.images.append(os.path.join(cls_folder, img_file))
                    self.labels.append(label_idx)
        
        print(f"Loaded {len(self.images)} images from {data_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label    = self.labels[idx]
        image    = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label, img_path


# ---- Transforms ----
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ---- Test it ----
if __name__ == '__main__':
    train_ds = ChestXrayDataset('data/chest_xray/train', train_transform)
    val_ds   = ChestXrayDataset('data/chest_xray/val',   val_transform)
    test_ds  = ChestXrayDataset('data/chest_xray/test',  val_transform)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False, num_workers=0)

    # Test one batch
    images, labels, paths = next(iter(train_loader))
    print(f"\nBatch image shape : {images.shape}")   # [32, 3, 224, 224]
    print(f"Batch labels shape: {labels.shape}")     # [32]
    print(f"Sample label      : {labels[0].item()} = {['NORMAL','PNEUMONIA'][labels[0]]}")
    print(f"\n✅ DataLoader working perfectly!")