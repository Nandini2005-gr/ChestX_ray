import torch
import torch.nn as nn
import torchvision.models as models
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import sys
sys.path.append('..')

from dataset import ChestXrayDataset, train_transform, val_transform

# ---- Build Model ----
def build_model(arch):
    num_classes = 2
    if arch == 'resnet101':
        model = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == 'densenet121':
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        model.classifier = nn.Linear(1024, num_classes)
    elif arch == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(1280, num_classes)
    elif arch == 'vgg16':
        model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        model.classifier[6] = nn.Linear(4096, num_classes)
    return model

# ---- Train One Model ----
def train_model(arch, train_loader, val_loader, epochs=5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*50}")
    print(f"Training {arch} on {device}")
    print(f"{'='*50}")

    model     = build_model(arch).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-4)
    scheduler = StepLR(optimizer, step_size=3, gamma=0.1)

    best_val_acc  = 0.0
    best_val_loss = float('inf')

    for epoch in range(epochs):
        # ---- Train ----
        model.train()
        train_loss    = 0
        train_correct = 0
        train_total   = 0

        for images, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item()
            _, predicted   = outputs.max(1)
            train_total   += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        # ---- Validate ----
        model.eval()
        val_loss    = 0
        val_correct = 0
        val_total   = 0

        with torch.no_grad():
            for images, labels, _ in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs        = model(images)
                loss           = criterion(outputs, labels)
                val_loss      += loss.item()
                _, predicted   = outputs.max(1)
                val_total     += labels.size(0)
                val_correct   += predicted.eq(labels).sum().item()

        train_acc = 100. * train_correct / train_total
        val_acc   = 100. * val_correct   / val_total
        avg_train = train_loss / len(train_loader)
        avg_val   = val_loss   / len(val_loader)

        print(f"Epoch {epoch+1}: "
              f"Train Loss={avg_train:.4f} Acc={train_acc:.1f}% | "
              f"Val Loss={avg_val:.4f} Acc={val_acc:.1f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), f'models/{arch}_best.pth')
            print(f"  ✅ Best model saved! Val Acc: {val_acc:.1f}%")

        scheduler.step()

    print(f"\n🏆 {arch} training complete! Best Val Acc: {best_val_acc:.1f}%")
    return model


# ---- Main ----
if __name__ == '__main__':
    # DataLoaders
    train_ds = ChestXrayDataset('data/chest_xray/train', train_transform)
    val_ds   = ChestXrayDataset('data/chest_xray/val',   val_transform)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=0)

    # Train all 4 models one by one
    for arch in ['densenet121', 'resnet101', 'vgg16']:
        train_model(arch, train_loader, val_loader, epochs=3)

    print("\n🎉 All 4 models trained and saved in models/ folder!")