import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision

# Monkey Patch
import torchvision.transforms.functional as F

sys.modules["torchvision.transforms.functional_tensor"] = F

import pytorchvideo.data
from pytorchvideo.data import labeled_video_dataset, make_clip_sampler
from pytorchvideo.transforms import (
    ApplyTransformToKey, Normalize, RandomShortSideScale, ShortSideScale, UniformTemporalSubsample
)
from torchvision.transforms import Compose, Lambda, RandomCrop, RandomHorizontalFlip, CenterCrop

def normalize_pixels(x):
    return x / 255.0


def main():
    # --- 1. M1/M2 SETUP ---
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"✅ Using Apple Silicon GPU (MPS).")
    else:
        device = torch.device("cpu")
        print(f"⚠️ MPS not found. Using CPU.")

    # --- 2. PATH SETUP ---
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(BASE_DIR, "BodyLanguageDataset")
    TRAIN_PATH = os.path.join(DATA_PATH, "train")
    VAL_PATH = os.path.join(DATA_PATH, "val")

    if not os.path.exists(TRAIN_PATH):
        print(f"❌ ERROR: Could not find folder at: {TRAIN_PATH}")
        sys.exit()

    # --- 3. HYPERPARAMETERS (OPTIMIZED FOR SPEED) ---
    BATCH_SIZE = 2  # Smaller batches = Less RAM usage
    NUM_WORKERS = 2  # Parallel loading = Faster speed
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 5

    # --- 4. TRANSFORMS ---
    mean, std = [0.45, 0.45, 0.45], [0.225, 0.225, 0.225]

    train_transform = Compose([
        ApplyTransformToKey(
            key="video",
            transform=Compose([
                UniformTemporalSubsample(16),
                Lambda(normalize_pixels),  # <--- USING NAMED FUNCTION HERE
                Normalize(mean, std),
                RandomShortSideScale(min_size=256, max_size=320),
                RandomCrop(224),
                RandomHorizontalFlip(p=0.5),
            ]),
        ),
    ])

    val_transform = Compose([
        ApplyTransformToKey(
            key="video",
            transform=Compose([
                UniformTemporalSubsample(16),
                Lambda(normalize_pixels),  # <--- USING NAMED FUNCTION HERE
                Normalize(mean, std),
                ShortSideScale(size=256),
                CenterCrop(224),
            ]),
        ),
    ])

    # --- 5. LOAD DATASETS ---
    print("--- Loading Data... ---")

    train_dataset = labeled_video_dataset(
        TRAIN_PATH,
        make_clip_sampler("uniform", 16 / 25),
        transform=train_transform,
        decode_audio=False
    )
    val_dataset = labeled_video_dataset(
        VAL_PATH,
        make_clip_sampler("uniform", 16 / 25),
        transform=val_transform,
        decode_audio=False
    )

    # Note: shuffle=False is required for IterableDatasets
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        persistent_workers=True
    )

    class_names = sorted(os.listdir(TRAIN_PATH))
    print(f"Classes found: {class_names}")

    # --- 6. MODEL SETUP ---
    print("--- Downloading I3D Model... ---")

    # SSL Fix for Mac
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context

    model = torch.hub.load('facebookresearch/pytorchvideo', 'i3d_r50', pretrained=True)
    for param in model.parameters(): param.requires_grad = False
    model.blocks[6].proj = nn.Linear(model.blocks[6].proj.in_features, len(class_names))
    model = model.to(device)

    # --- 7. TRAINING LOOP ---
    print("--- Starting Training ---")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.blocks[6].proj.parameters(), lr=LEARNING_RATE)

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        model.train()
        running_loss = 0.0
        batch_count = 0

        for i, batch in enumerate(train_loader):
            video = batch["video"].to(device)
            label = batch["label"].to(device)

            optimizer.zero_grad()
            output = model(video)
            loss = criterion(output, label)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            batch_count += 1

            # Print every 10 batches
            if i % 10 == 0:
                print(f"  Batch {i} | Loss: {loss.item():.4f}")

        avg_loss = running_loss / batch_count if batch_count > 0 else 0
        print(f"  >> Train Loss: {avg_loss:.4f}")

        print("  >> Validating...")
        model.eval()
        correct = 0;
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                video = batch["video"].to(device)
                label = batch["label"].to(device)
                output = model(video)
                _, predicted = torch.max(output.data, 1)
                total += label.size(0)
                correct += (predicted == label).sum().item()
        acc = 100 * correct / total if total > 0 else 0
        print(f"  >> Validation Accuracy: {acc:.2f}%")

        torch.save(model.state_dict(), f"model_epoch_{epoch + 1}.pth")
        print(f"  💾 Saved model_epoch_{epoch + 1}.pth")


if __name__ == '__main__':
    main()