"""
Dermal Image Classification Training Script (v3 — High Accuracy)
=================================================================
EfficientNet-B3 with OneCycleLR, progressive unfreezing, light label
smoothing, and TTA evaluation for 10 dermatological conditions.
Target: 95%+ validation accuracy.
"""

import os
import json
import time
import copy
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from torchvision import datasets, transforms, models
from torch.amp import autocast, GradScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

# ─── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR = r"d:\NIVARA\IMG_CLASSES"
MODEL_SAVE_PATH = os.path.join(DATA_DIR, "dermal_model.pth")
CLASS_NAMES_PATH = os.path.join(DATA_DIR, "class_names.json")
RESULTS_DIR = os.path.join(DATA_DIR, "training_results")

IMG_SIZE = 300
BATCH_SIZE = 16
NUM_EPOCHS = 60
HEAD_EPOCHS = 5        # Head-only warmup
UNFREEZE_EPOCH = 5     # When to unfreeze backbone
EARLY_STOP_PATIENCE = 12
NUM_WORKERS = 0
LR_HEAD = 1e-3
LR_BACKBONE = 3e-4     # Higher backbone peak LR to escape local minima
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.02  # Very light smoothing for high confidence
SEED = 42
TTA_AUGMENTS = 5        # Number of TTA views for evaluation

# ─── Reproducibility ──────────────────────────────────────────────────────────
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Force NVIDIA GPU + Max Performance ────────────────────────────────────────
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_device(0)

# Identify valid class directories (those starting with a digit)
VALID_CLASSES = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d)) and d[0].isdigit()
])


class FilteredImageFolder(datasets.ImageFolder):
    """ImageFolder that only discovers valid class directories (digit-prefixed)."""
    def find_classes(self, directory):
        classes = VALID_CLASSES
        class_to_idx = {c: i for i, c in enumerate(classes)}
        return classes, class_to_idx

print(f"Using device: {device}")
if device.type == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


def get_transforms():
    """Training augmentation + validation transforms."""
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE + 32),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    return train_transform, val_transform


def get_tta_transforms():
    """TTA transforms for evaluation — multiple augmented views."""
    return [
        # Original (center crop)
        transforms.Compose([
            transforms.Resize(IMG_SIZE + 32),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        # Horizontal flip
        transforms.Compose([
            transforms.Resize(IMG_SIZE + 32),
            transforms.CenterCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        # Slight rotation + crop
        transforms.Compose([
            transforms.Resize(IMG_SIZE + 48),
            transforms.RandomRotation(15),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        # Vertical flip
        transforms.Compose([
            transforms.Resize(IMG_SIZE + 32),
            transforms.CenterCrop(IMG_SIZE),
            transforms.RandomVerticalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        # Slight scale variation
        transforms.Compose([
            transforms.Resize(IMG_SIZE + 64),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
    ]


def create_balanced_dataloaders():
    """Create train/val dataloaders with class-balanced sampling."""
    print("\nLoading dataset...")

    basic_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    print(f"   Valid class directories: {len(VALID_CLASSES)}")
    full_dataset = FilteredImageFolder(DATA_DIR, transform=basic_transform)

    class_names = full_dataset.classes
    clean_names = []
    for name in class_names:
        parts = name.split('. ', 1)
        clean = parts[-1] if len(parts) > 1 else name
        clean = clean.rsplit(' ', 1)[0] if clean.rsplit(' ', 1)[-1].replace('.', '').replace('k', '').isdigit() else clean
        clean = clean.rstrip(' -')
        clean_names.append(clean)

    print(f"   Found {len(full_dataset)} images in {len(class_names)} classes:")
    targets = np.array(full_dataset.targets)
    class_counts = Counter(targets)
    for idx, (orig, clean) in enumerate(zip(class_names, clean_names)):
        print(f"   [{idx}] {clean}: {class_counts[idx]} images")

    with open(CLASS_NAMES_PATH, 'w') as f:
        json.dump(clean_names, f, indent=2)
    print(f"\n   Class names saved to {CLASS_NAMES_PATH}")

    # Stratified train/val split (80/20)
    indices = list(range(len(full_dataset)))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, stratify=targets, random_state=SEED
    )
    print(f"\n   Train: {len(train_idx)} | Val: {len(val_idx)}")

    train_transform, val_transform = get_transforms()
    train_dataset = FilteredImageFolder(DATA_DIR, transform=train_transform)
    val_dataset = FilteredImageFolder(DATA_DIR, transform=val_transform)
    train_subset = Subset(train_dataset, train_idx)
    val_subset = Subset(val_dataset, val_idx)

    # ─── Balanced sampling ─────────────────────────────────────────────────
    train_targets = targets[train_idx]
    train_class_counts = Counter(train_targets)
    num_classes = len(class_names)

    class_weights = {c: 1.0 / count for c, count in train_class_counts.items()}
    sample_weights = [class_weights[t] for t in train_targets]
    sample_weights = torch.DoubleTensor(sample_weights)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_idx),
        replacement=True,
    )

    # Class weights for loss (standard inverse frequency)
    total = sum(train_class_counts.values())
    loss_weights = torch.FloatTensor([
        total / (num_classes * train_class_counts[i]) for i in range(num_classes)
    ]).to(device)

    print(f"\n   Class weights for loss:")
    for i, w in enumerate(loss_weights):
        print(f"      {clean_names[i]}: {w:.2f}")

    train_loader = DataLoader(
        train_subset, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_subset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS > 0),
    )

    return train_loader, val_loader, clean_names, loss_weights, num_classes, val_idx


def create_model(num_classes):
    """Create EfficientNet-B3 with custom classifier head."""
    print("\nCreating EfficientNet-B3 model...")

    model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)

    # Freeze all backbone initially
    for param in model.features.parameters():
        param.requires_grad = False

    # Custom classifier head
    in_features = model.classifier[1].in_features  # 1536 for B3
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.SiLU(),
        nn.Dropout(p=0.2),
        nn.Linear(512, num_classes),
    )

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total params: {total_params:,}")
    print(f"   Trainable params: {trainable_params:,}")

    return model


def train_model(model, train_loader, val_loader, class_names, loss_weights, num_classes, resume=False):
    """Train with progressive unfreezing or resume from checkpoint."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    criterion = nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=LABEL_SMOOTHING)
    scaler = GradScaler("cuda")
    
    start_epoch = 0
    best_val_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    if resume and os.path.exists(MODEL_SAVE_PATH):
        print("\n=== Resuming from Checkpoint ===")
        checkpoint = torch.load(MODEL_SAVE_PATH, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        best_val_acc = checkpoint.get('val_acc', 0.0)
        start_epoch = checkpoint.get('epoch', 0) + 1
        best_model_wts = copy.deepcopy(model.state_dict())
        print(f"Loaded epoch {start_epoch-1} with Val Acc: {best_val_acc:.4f}\n")
        
        # Unfreeze backbone
        for param in model.features.parameters():
            param.requires_grad = True
            
        # Lower learning rate for final push
        optimizer = optim.AdamW([
            {'params': model.features.parameters(), 'lr': 5e-5},
            {'params': model.classifier.parameters(), 'lr': 1e-4},
        ], weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=(NUM_EPOCHS - start_epoch) * len(train_loader), eta_min=1e-6)
    else:
        # Phase 1: Head only
        head_params = list(model.classifier.parameters())
        optimizer = optim.AdamW(head_params, lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=LR_HEAD,
            steps_per_epoch=len(train_loader),
            epochs=HEAD_EPOCHS,
            pct_start=0.3,
        )

    patience_counter = 0

    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
    }

    print(f"\nTraining for {NUM_EPOCHS} epochs (v3 - Target 95%+)...")
    print(f"   Phase 1: Head only (epochs 1-{HEAD_EPOCHS})")
    print(f"   Phase 2: Full fine-tuning (epochs {HEAD_EPOCHS+1}+)")
    print(f"   Label smoothing: {LABEL_SMOOTHING} | OneCycleLR | TTA eval")
    print(f"   Backbone LR: {LR_BACKBONE} | Early stop patience: {EARLY_STOP_PATIENCE}\n")

    total_start = time.time()

    for epoch in range(start_epoch, NUM_EPOCHS):
        epoch_start = time.time()

        # ─── Progressive Unfreezing ────────────────────────────────────────
        if not resume and epoch == HEAD_EPOCHS:
            print(f"\n   Unfreezing backbone for fine-tuning...")
            for param in model.features.parameters():
                param.requires_grad = True

            # Differential LR: backbone gets a stronger peak LR
            optimizer = optim.AdamW([
                {'params': model.features.parameters(), 'lr': LR_BACKBONE},
                {'params': model.classifier.parameters(), 'lr': LR_HEAD * 0.3},
            ], weight_decay=WEIGHT_DECAY)

            # OneCycleLR for fine-tuning phase
            scheduler = optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=[LR_BACKBONE, LR_HEAD * 0.3],
                steps_per_epoch=len(train_loader),
                epochs=NUM_EPOCHS - HEAD_EPOCHS,
                pct_start=0.1,
                anneal_strategy='cos',
            )

        # ─── Training Phase ────────────────────────────────────────────────
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]",
                         leave=False, ncols=100)
        for inputs, labels in train_bar:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda"):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            _, preds = torch.max(outputs, 1)
            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            running_corrects += torch.sum(preds == labels).item()
            total_samples += batch_size

            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / total_samples
        train_acc = running_corrects / total_samples

        # ─── Validation Phase ──────────────────────────────────────────────
        model.eval()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with autocast("cuda"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                _, preds = torch.max(outputs, 1)
                batch_size = inputs.size(0)
                running_loss += loss.item() * batch_size
                running_corrects += torch.sum(preds == labels).item()
                total_samples += batch_size

        val_loss = running_loss / total_samples
        val_acc = running_corrects / total_samples

        epoch_time = time.time() - epoch_start

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        phase_str = "HEAD" if epoch < HEAD_EPOCHS else "FULL"
        print(f"   Epoch {epoch+1:2d}/{NUM_EPOCHS} [{phase_str}] | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"Time: {epoch_time:.1f}s")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save({
                'model_state_dict': best_model_wts,
                'class_names': class_names,
                'num_classes': num_classes,
                'val_acc': best_val_acc,
                'epoch': epoch,
            }, MODEL_SAVE_PATH)
            patience_counter = 0
            print(f"   >>> Best model saved! Val Acc: {best_val_acc:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\n   Early stopping at epoch {epoch+1} (patience={EARLY_STOP_PATIENCE})")
                break

    total_time = time.time() - total_start
    print(f"\nTraining complete in {total_time/60:.1f} minutes")
    print(f"   Best Validation Accuracy: {best_val_acc:.4f}")

    model.load_state_dict(best_model_wts)
    plot_training_curves(history)

    return model, history


def plot_training_curves(history):
    """Save training loss/accuracy plots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs_range = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs_range, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs_range, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training & Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs_range, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs_range, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training & Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'training_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Training curves saved to {RESULTS_DIR}/training_curves.png")


def evaluate_with_tta(model, val_idx, class_names):
    """Evaluate with Test-Time Augmentation — average predictions from multiple views."""
    print(f"\nEvaluating with TTA ({TTA_AUGMENTS} augmented views)...")

    tta_transforms = get_tta_transforms()
    model.eval()
    all_preds = []
    all_labels = []

    # Create separate datasets for each TTA transform
    tta_datasets = []
    for t in tta_transforms:
        ds = FilteredImageFolder(DATA_DIR, transform=t)
        tta_datasets.append(Subset(ds, val_idx))

    # Create loaders
    tta_loaders = [
        DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                   num_workers=NUM_WORKERS, pin_memory=True)
        for ds in tta_datasets
    ]

    # Get number of batches
    num_batches = len(tta_loaders[0])
    all_labels = []

    # Process batch by batch, averaging across TTA views
    loader_iters = [iter(loader) for loader in tta_loaders]

    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc="TTA Eval", leave=False):
            avg_outputs = None
            labels = None

            for view_idx, loader_iter in enumerate(loader_iters):
                try:
                    inputs, batch_labels = next(loader_iter)
                except StopIteration:
                    break

                inputs = inputs.to(device, non_blocking=True)
                if labels is None:
                    labels = batch_labels

                with autocast("cuda"):
                    outputs = model(inputs)
                    probs = torch.softmax(outputs, dim=1)

                if avg_outputs is None:
                    avg_outputs = probs.cpu()
                else:
                    avg_outputs += probs.cpu()

            avg_outputs /= len(tta_transforms)
            preds = torch.argmax(avg_outputs, dim=1)
            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())

    # Classification report
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        digits=4,
    )
    print("\n" + report)

    with open(os.path.join(RESULTS_DIR, 'classification_report.txt'), 'w') as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    short_names = [n[:20] + '...' if len(n) > 20 else n for n in class_names]
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=short_names,
           yticklabels=short_names,
           ylabel='True Label',
           xlabel='Predicted Label',
           title='Confusion Matrix (with TTA)')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Confusion matrix saved to {RESULTS_DIR}/confusion_matrix.png")

    return report


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print("  DERMAL IMAGE CLASSIFICATION - Training Pipeline v3")
    print("  EfficientNet-B3 | OneCycleLR | TTA | Target 95%+")
    print("=" * 70)

    # Create dataloaders
    train_loader, val_loader, class_names, loss_weights, num_classes, val_idx = create_balanced_dataloaders()

    # Create model
    model = create_model(num_classes)

    # Train
    model, history = train_model(model, train_loader, val_loader, class_names, loss_weights, num_classes, resume=True)

    # Evaluate with TTA
    evaluate_with_tta(model, val_idx, class_names)

    print("\n" + "=" * 70)
    print(f"  Model saved to: {MODEL_SAVE_PATH}")
    print(f"  Class names saved to: {CLASS_NAMES_PATH}")
    print(f"  Results saved to: {RESULTS_DIR}/")
    print("=" * 70)
