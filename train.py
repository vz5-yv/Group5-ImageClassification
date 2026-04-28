import argparse
import copy
import os
import pickle
import random
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import MyCNN


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_transforms(input_size=64):
    train_transform = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    return train_transform, val_transform


def prepare_data(
    data_dir,
    input_size=64,
    batch_size=32,
    validation_split=0.2,
    seed=42,
    num_workers=0,
):
    train_transform, val_transform = get_transforms(input_size=input_size)
    full_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)

    val_size = max(1, int(len(full_dataset) * validation_split))
    train_size = len(full_dataset) - val_size
    if train_size <= 0:
        raise ValueError("Dataset is too small for current validation_split.")

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

    # Keep train augmentations, but disable augmentations for validation set.
    val_dataset.dataset = copy.deepcopy(full_dataset)
    val_dataset.dataset.transform = val_transform

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, full_dataset.classes


def setup_training_env():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def run_one_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    if is_train:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    correct_preds = 0
    total_samples = 0

    with torch.set_grad_enabled(is_train):
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            correct_preds += (predicted == labels).sum().item()
            total_samples += labels.size(0)

    avg_loss = running_loss / max(1, total_samples)
    avg_acc = 100.0 * correct_preds / max(1, total_samples)
    return avg_loss, avg_acc


def train_model(args):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "Train")

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    set_seed(args.seed)
    device = setup_training_env()

    print("Preparing data...")
    train_loader, val_loader, classes = prepare_data(
        data_dir=data_dir,
        input_size=args.input_size,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    print(f"Classes found ({len(classes)}): {classes}")
    print(
        f"Train samples: {len(train_loader.dataset)} | "
        f"Val samples: {len(val_loader.dataset)}"
    )

    model = MyCNN(num_classes=len(classes), input_size=args.input_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    print("Training script setup successfully!")
    print(f"- Loss Function: {criterion.__class__.__name__}")
    print(
        f"- Optimizer: {optimizer.__class__.__name__} "
        f"(LR: {args.learning_rate}, Weight Decay: {args.weight_decay})"
    )
    print(
        f"- Scheduler: ReduceLROnPlateau(factor=0.5, patience=2) | "
        f"EarlyStopping patience={args.early_stopping_patience}"
    )
    print(f"\nStarting training for up to {args.epochs} epochs...")

    best_val_acc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    best_model = copy.deepcopy(model).cpu()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        train_loss, train_acc = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )
        val_loss, val_acc = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
        )
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_seconds = time.time() - epoch_start

        print(
            f"Epoch [{epoch}/{args.epochs}] | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"LR: {current_lr:.6f} | Time: {epoch_seconds:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            best_model = copy.deepcopy(model).cpu()
            print(f"  -> New best model at epoch {epoch} (val_acc={val_acc:.2f}%).")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.early_stopping_patience:
            print(
                f"Early stopping triggered after {epoch} epochs "
                f"(no val_acc improvement for {args.early_stopping_patience} epochs)."
            )
            break

    print("\nSaving best model...")
    model_path = os.path.join(base_dir, "image_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)

    print("Training completed.")
    print(f"Best epoch: {best_epoch} | Best val acc: {best_val_acc:.2f}%")
    print(f"Model saved successfully to '{model_path}'")


def parse_args():
    parser = argparse.ArgumentParser(description="Train MyCNN image classifier.")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for dataloaders.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for optimizer.")
    parser.add_argument("--input-size", type=int, default=64, help="Input image size.")
    parser.add_argument("--validation-split", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=5,
        help="Stop training if val accuracy does not improve for N epochs.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(args)