"""Train an open/closed eye classifier from the MRL Eye Dataset."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from eye_state_model import (
    CLOSED_INDEX,
    IMAGE_SIZE,
    OPEN_INDEX,
    EyeStateNet,
    available_device,
    preprocess_eye,
)


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
Sample = Tuple[Path, int, str]


def label_from_path(path: Path) -> int:
    fields = path.stem.split("_")
    if len(fields) >= 8 and fields[0].startswith("s") and fields[0][1:].isdigit():
        if fields[4] == "0":
            return CLOSED_INDEX
        if fields[4] == "1":
            return OPEN_INDEX

    parts = [part.lower().replace("_", " ").replace("-", " ") for part in path.parts]
    if any("closed" in part or "close" in part for part in parts):
        return CLOSED_INDEX
    if any("open" in part for part in parts):
        return OPEN_INDEX
    raise ValueError(f"Could not determine open/closed label from folder path: {path}")


def image_files(split_dir: Path) -> List[Sample]:
    samples = []
    for path in sorted(split_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            try:
                subject_id = path.stem.split("_", 1)[0]
                samples.append((path, label_from_path(path), subject_id))
            except ValueError:
                continue
    return samples


def resolve_data_root(path: Path) -> Tuple[Path, bool]:
    candidates = ((path, True), (path / "data", True), (path, False))
    for candidate, has_splits in candidates:
        if not candidate.is_dir():
            continue
        if not has_splits:
            if image_files(candidate):
                return candidate, False
            continue
        if (candidate / "train").is_dir():
            return candidate, True
    raise FileNotFoundError(
        f"Expected train/ under {path} (or {path}/data), or labeled MRL images "
        "in subject folders directly under the selected folder."
    )


def split_training_samples(
    samples: List[Sample], validation_fraction: float, seed: int
) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    by_subject = {}
    subject_counts = {}
    class_totals = {CLOSED_INDEX: 0, OPEN_INDEX: 0}
    for sample in samples:
        by_subject.setdefault(sample[2], []).append(sample)
        class_totals[sample[1]] += 1
        counts = subject_counts.setdefault(sample[2], {CLOSED_INDEX: 0, OPEN_INDEX: 0})
        counts[sample[1]] += 1

    fractions = {
        "train": 1.0 - 2.0 * validation_fraction,
        "validation": validation_fraction,
        "test": validation_fraction,
    }
    rng = random.Random(seed)
    subjects = list(by_subject)
    if len(subjects) < 3:
        raise ValueError("Need at least three subjects to create train, validation, and test splits.")

    train_subject_count = max(1, round(len(subjects) * fractions["train"]))
    validation_subject_count = max(1, round(len(subjects) * fractions["validation"]))
    if train_subject_count + validation_subject_count >= len(subjects):
        train_subject_count = len(subjects) - 2
        validation_subject_count = 1

    best_splits = None
    best_cost = float("inf")
    for _ in range(500):
        shuffled_subjects = subjects.copy()
        rng.shuffle(shuffled_subjects)
        partitions = (
            shuffled_subjects[:train_subject_count],
            shuffled_subjects[
                train_subject_count:train_subject_count + validation_subject_count
            ],
            shuffled_subjects[train_subject_count + validation_subject_count:],
        )
        partition_counts = []
        cost = 0.0
        for partition, split_name in zip(partitions, ("train", "validation", "test")):
            counts = {CLOSED_INDEX: 0, OPEN_INDEX: 0}
            for subject in partition:
                for label in (CLOSED_INDEX, OPEN_INDEX):
                    counts[label] += subject_counts[subject][label]
            partition_counts.append(counts)
            for label in (CLOSED_INDEX, OPEN_INDEX):
                target = max(class_totals[label] * fractions[split_name], 1)
                cost += ((counts[label] - target) / target) ** 2
        if cost < best_cost and all(
            counts[CLOSED_INDEX] and counts[OPEN_INDEX] for counts in partition_counts
        ):
            best_cost = cost
            best_splits = partitions

    if best_splits is None:
        raise ValueError("Could not create subject-level splits containing both eye states.")

    result = []
    for partition in best_splits:
        partition_samples = [
            sample for subject in partition for sample in by_subject[subject]
        ]
        rng.shuffle(partition_samples)
        result.append(partition_samples)
    return tuple(result)


class EyeImageDataset(Dataset):
    def __init__(self, samples: List[Sample], augment: bool = False) -> None:
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label, _ = self.samples[index]
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"Could not read training image: {path}")
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)

        if self.augment:
            if random.random() < 0.5:
                image = cv2.flip(image, 1)
            if random.random() < 0.5:
                brightness = random.uniform(0.8, 1.2)
                contrast = random.uniform(0.8, 1.2)
                image = np.clip((image.astype(np.float32) - 127.5) * contrast
                                + 127.5 * brightness, 0, 255).astype(np.uint8)

        image_tensor = preprocess_eye(image)
        return image_tensor, torch.tensor(label, dtype=torch.long)


def evaluate(model, loader, loss_function, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            total_loss += loss_function(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PyTorch open/closed eye classifier.")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Dataset folder containing train/ or extracted MRL subject folders.")
    parser.add_argument("--output", type=Path, default=Path("eye_state_model.pth"),
                        help="Where to save the best validation checkpoint.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-fraction", type=float, default=0.15,
                        help="Fraction of subjects for validation and test when no test/ folder exists.")
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        print("Epochs and batch size must be at least 1.", file=sys.stderr)
        return 2
    if not 0.0 < args.validation_fraction < 0.5:
        print("Validation fraction must be greater than 0 and less than 0.5.", file=sys.stderr)
        return 2

    try:
        data_root, has_splits = resolve_data_root(args.data_dir)
        if has_splits:
            train_samples = image_files(data_root / "train")
            if not train_samples:
                print(f"No labeled eye images found under {data_root / 'train'}.", file=sys.stderr)
                return 2
            training_samples, validation_samples, generated_test_samples = split_training_samples(
                train_samples, args.validation_fraction / 2.0, args.seed
            )
        else:
            all_samples = image_files(data_root)
            if not all_samples:
                print(f"No labeled eye images found under {data_root}.", file=sys.stderr)
                return 2
            training_samples, validation_samples, generated_test_samples = split_training_samples(
                all_samples, args.validation_fraction, args.seed
            )
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2

    test_dir = data_root / "test" if has_splits else None
    test_samples = image_files(test_dir) if test_dir is not None and test_dir.is_dir() else generated_test_samples

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = available_device()
    train_loader = DataLoader(
        EyeImageDataset(training_samples, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        EyeImageDataset(validation_samples),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        EyeImageDataset(test_samples),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    ) if test_samples else None

    model = EyeStateNet().to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_validation_accuracy = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Training on {device}; {len(training_samples)} train, "
          f"{len(validation_samples)} validation, {len(test_samples)} test images.")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)

        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, loss_function, device
        )
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={total_loss / len(training_samples):.4f} "
            f"val_loss={validation_loss:.4f} val_accuracy={validation_accuracy:.1%}"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            torch.save({
                "model_state_dict": model.cpu().state_dict(),
                "class_names": ["closed", "open"],
                "image_size": IMAGE_SIZE,
            }, str(args.output))
            model.to(device)

    print(f"Saved best validation model to {args.output}")
    if test_loader is not None:
        checkpoint = torch.load(str(args.output), map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_loss, test_accuracy = evaluate(model, test_loader, loss_function, device)
        print(f"Test loss={test_loss:.4f} test_accuracy={test_accuracy:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
