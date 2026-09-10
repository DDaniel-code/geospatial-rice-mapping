"""Train the dual-stream Sentinel-1/Sentinel-2 classifier."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm

from .dataset import RiceDataset
from .model import DualStreamRiceModel


NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="CSV containing label/is_rice and optional year columns.")
    parser.add_argument("--s1-dir", required=True, help="Directory containing Sentinel-1 radar images.")
    parser.add_argument("--s2-dir", required=True, help="Directory containing Sentinel-2 optical images.")
    parser.add_argument("--output-dir", default="outputs/rice-mapping")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(args):
    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            NORMALIZE,
        ]
    )
    val_transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor(), NORMALIZE]
    )

    train_source = RiceDataset(args.csv, args.s1_dir, args.s2_dir, train_transform)
    val_source = RiceDataset(args.csv, args.s1_dir, args.s2_dir, val_transform)
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(train_source), generator=generator).tolist()
    split = int(0.8 * len(indices))
    train_dataset = Subset(train_source, indices[:split])
    val_dataset = Subset(val_source, indices[split:])

    return (
        DataLoader(train_dataset, args.batch_size, shuffle=True, num_workers=args.workers),
        DataLoader(val_dataset, args.batch_size, shuffle=False, num_workers=args.workers),
    )


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = build_loaders(args)
    print(f"Device: {device}; train={len(train_loader.dataset)}, val={len(val_loader.dataset)}")

    model = DualStreamRiceModel(
        num_classes=2,
        pretrained=not args.no_pretrained,
        freeze_backbone=args.freeze_backbone,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    best_weights = copy.deepcopy(model.state_dict())
    best_accuracy = 0.0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        for phase, loader in (("train", train_loader), ("val", val_loader)):
            model.train(phase == "train")
            running_loss = 0.0
            running_correct = 0
            for batch in tqdm(loader, desc=phase):
                s1 = batch["s1"].to(device)
                s2 = batch["s2"].to(device)
                labels = batch["label"].to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(s1, s2)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * s1.size(0)
                running_correct += (outputs.argmax(dim=1) == labels).sum().item()

            if phase == "train":
                scheduler.step()
            epoch_loss = running_loss / len(loader.dataset)
            epoch_accuracy = running_correct / len(loader.dataset)
            print(f"{phase}: loss={epoch_loss:.4f}, accuracy={epoch_accuracy:.4f}")
            if phase == "val" and epoch_accuracy > best_accuracy:
                best_accuracy = epoch_accuracy
                best_weights = copy.deepcopy(model.state_dict())
                torch.save(best_weights, output_dir / "best_model.pth")

    elapsed = time.time() - started
    print(f"Training complete in {elapsed / 60:.1f} min; best validation accuracy={best_accuracy:.4f}")


if __name__ == "__main__":
    main()
