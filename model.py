from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

IMG_SIZE = 128
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MIN_AGE = 1.0
MAX_AGE = 116.0


class AgePredictorModel(nn.Module):
    """Transfer-learning age predictor built on MobileNetV3-Small."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
        in_features = backbone.classifier[0].in_features
        backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.Hardswish(),
            nn.Dropout(p=0.3),
            nn.Linear(256, 64),
            nn.Hardswish(),
            nn.Dropout(p=0.2),
            nn.Linear(64, 1),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def get_train_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.82, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
    ])


def get_eval_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_trained_model(
    model_path: str | Path = "age_prediction_model.pth",
    device: torch.device | None = None,
) -> tuple[AgePredictorModel, torch.device]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = AgePredictorModel(pretrained=False).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


def crop_face(
    img_bgr: np.ndarray, x: int, y: int, w: int, h: int
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop detected face with proportional padding matching UTKFace framing."""
    pad_x = int(w * 0.20)
    pad_top = int(h * 0.30)
    pad_bottom = int(h * 0.15)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_top)
    x2 = min(img_bgr.shape[1], x + w + pad_x)
    y2 = min(img_bgr.shape[0], y + h + pad_bottom)

    return img_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)


def predict_age_pil(
    model: nn.Module,
    pil_image: Image.Image,
    device: torch.device,
    transform: transforms.Compose | None = None,
    use_tta: bool = True,
) -> float:
    """Predict age from a PIL face image, optionally averaging with a horizontal flip."""
    if transform is None:
        transform = get_eval_transform()

    tensors = [transform(pil_image)]
    if use_tta:
        tensors.append(transform(ImageOps.mirror(pil_image)))

    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        preds = model(batch).squeeze(1)
        age = preds.mean().item()

    return float(np.clip(age, MIN_AGE, MAX_AGE))
