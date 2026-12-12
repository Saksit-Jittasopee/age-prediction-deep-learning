import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from model import (
    AgePredictorModel,
    IMG_SIZE,
    get_eval_transform,
    get_train_transform,
)

DATA_DIR = Path("./dataset/UTKFace")
MODEL_SAVE_PATH = Path("./age_prediction_model.pth")
BATCH_SIZE = 64
WARMUP_EPOCHS = 1
FINETUNE_EPOCHS = 7
VAL_RATIO = 0.15
SEED = 42
NUM_WORKERS = 4


class UTKFaceDataset(Dataset):
    def __init__(self, root_dir: Path, image_files: list[str], transform=None):
        self.root_dir = Path(root_dir)
        self.image_files = image_files
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int):
        img_name = self.image_files[idx]
        img_path = self.root_dir / img_name
        age = float(img_name.split("_")[0])

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor([age], dtype=torch.float32)


def load_image_list(data_dir: Path) -> list[str]:
    valid_files = []
    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".jpg"):
            continue
        try:
            age = float(fname.split("_")[0])
            if 1.0 <= age <= 116.0:
                valid_files.append(fname)
        except ValueError:
            continue
    return valid_files


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_abs_err = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, ages in loader:
            images, ages = images.to(device), ages.to(device)
            outputs = model(images)
            loss = criterion(outputs, ages)

            batch_size = ages.size(0)
            total_loss += loss.item() * batch_size
            total_abs_err += torch.abs(outputs - ages).sum().item()
            total_samples += batch_size

    return total_loss / total_samples, total_abs_err / total_samples


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_abs_err = 0.0
    total_samples = 0

    for step, (images, ages) in enumerate(loader, start=1):
        images, ages = images.to(device), ages.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, ages)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        batch_size = ages.size(0)
        total_loss += loss.item() * batch_size
        total_abs_err += torch.abs(outputs.detach() - ages).sum().item()
        total_samples += batch_size

        if step % 100 == 0 or step == len(loader):
            print(
                f"  step {step:3d}/{len(loader)} | running MAE: {total_abs_err / total_samples:.2f}",
                flush=True,
            )

    return total_loss / total_samples, total_abs_err / total_samples


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} (threads={torch.get_num_threads()})...", flush=True)

    all_files = load_image_list(DATA_DIR)
    rng = random.Random(SEED)
    rng.shuffle(all_files)

    val_size = int(len(all_files) * VAL_RATIO)
    val_files = all_files[:val_size]
    train_files = all_files[val_size:]
    print(f"Dataset split: {len(train_files)} train / {len(val_files)} val", flush=True)

    train_dataset = UTKFaceDataset(DATA_DIR, train_files, transform=get_train_transform(IMG_SIZE))
    val_dataset = UTKFaceDataset(DATA_DIR, val_files, transform=get_eval_transform(IMG_SIZE))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
    )

    model = AgePredictorModel(pretrained=True).to(device)
    criterion = nn.SmoothL1Loss(beta=2.0)

    best_val_mae = float("inf")
    total_epochs = WARMUP_EPOCHS + FINETUNE_EPOCHS

    # Stage 1: Warmup classifier head with frozen backbone
    print(f"\n--- Stage 1: Head warmup ({WARMUP_EPOCHS} epochs) ---", flush=True)
    for param in model.backbone.features.parameters():
        param.requires_grad = False

    optimizer = optim.AdamW(model.backbone.classifier.parameters(), lr=3e-3, weight_decay=1e-4)

    for epoch in range(1, WARMUP_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_mae = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_mae = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0
        marker = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            marker = " *saved*"
        print(
            f"Epoch {epoch:2d}/{total_epochs} | "
            f"Train Loss: {train_loss:.3f}, MAE: {train_mae:.2f} | "
            f"Val Loss: {val_loss:.3f}, MAE: {val_mae:.2f} | {dt:.1f}s{marker}",
            flush=True,
        )

    # Stage 2: Fine-tune high-level backbone blocks (features[4:]) + classifier
    print(f"\n--- Stage 2: Fine-tuning features[4:] + head ({FINETUNE_EPOCHS} epochs) ---", flush=True)
    for i, layer in enumerate(model.backbone.features):
        if i >= 4:
            for param in layer.parameters():
                param.requires_grad = True

    trainable_backbone = [p for p in model.backbone.features.parameters() if p.requires_grad]
    optimizer = optim.AdamW(
        [
            {"params": trainable_backbone, "lr": 8e-4},
            {"params": model.backbone.classifier.parameters(), "lr": 1.5e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINETUNE_EPOCHS, eta_min=1e-5)

    for epoch in range(WARMUP_EPOCHS + 1, total_epochs + 1):
        t0 = time.time()
        train_loss, train_mae = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_mae = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        dt = time.time() - t0
        marker = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            marker = " *saved*"
        print(
            f"Epoch {epoch:2d}/{total_epochs} | "
            f"Train Loss: {train_loss:.3f}, MAE: {train_mae:.2f} | "
            f"Val Loss: {val_loss:.3f}, MAE: {val_mae:.2f} | {dt:.1f}s{marker}",
            flush=True,
        )

    print(f"\nTraining complete! Best Validation MAE: {best_val_mae:.3f} years", flush=True)


if __name__ == "__main__":
    main()
