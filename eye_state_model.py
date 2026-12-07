"""PyTorch model used to classify cropped eyes as open or closed."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch import nn


IMAGE_SIZE = 64
CLOSED_INDEX = 0
OPEN_INDEX = 1


class EyeStateNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64, 2),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def available_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def preprocess_eye(image: np.ndarray) -> torch.Tensor:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    return torch.from_numpy(image).unsqueeze(0)


def classify_closed_probability(
    closed_probability: float,
    close_threshold: float,
    open_threshold: float,
) -> Optional[bool]:
    if not 0.0 <= open_threshold < close_threshold <= 1.0:
        raise ValueError("Expected 0 <= open threshold < close threshold <= 1.")
    if closed_probability >= close_threshold:
        return True
    if closed_probability <= open_threshold:
        return False
    return None


class EyeStateClassifier:
    def __init__(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError(f"{checkpoint_path} is not a valid eye-state model checkpoint.")
        if checkpoint.get("class_names") != ["closed", "open"]:
            raise ValueError(f"{checkpoint_path} does not use the expected open/closed class order.")

        self.device = available_device()
        self.model = EyeStateNet()
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def predict_closed(
        self,
        eye_image: np.ndarray,
        close_threshold: float = 0.65,
        open_threshold: float = 0.35,
    ) -> Optional[bool]:
        if eye_image.size == 0:
            return None
        tensor = preprocess_eye(eye_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]

        closed_probability = float(probabilities[CLOSED_INDEX].item())
        return classify_closed_probability(
            closed_probability,
            close_threshold=close_threshold,
            open_threshold=open_threshold,
        )
