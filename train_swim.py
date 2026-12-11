
import os
import json
import time
import h5py
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision.models import swin_t
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Configuration
DATA_DIR = "data/raw/v4"
STATS_DIR = "data/processed"
OUTPUT_DIR = "outputs/SwinTransformer"

BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 0.0001
NUM_CLASSES = 17

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Device:", DEVICE)


# Load normalization statistics
def load_stats(filename, channels):
    with open(os.path.join(STATS_DIR, filename)) as f:
        stats = json.load(f)

    def search(obj, keys):
        if isinstance(obj, dict):
            for key in keys:
                if key in obj:
                    return obj[key]
            for value in obj.values():
                result = search(value, keys)
                if result is not None:
                    return result
        return None

    mean = search(stats, ["mean", "channel_mean"])
    std = search(stats, ["std", "channel_std"])

    if mean is None or std is None:
        raise ValueError(f"Mean/std not found in {filename}")

    mean = np.asarray(mean, dtype=np.float32).reshape(-1)
    std = np.asarray(std, dtype=np.float32).reshape(-1)

    if len(mean) != channels or len(std) != channels:
        raise ValueError(f"Expected {channels} channel statistics")

    return mean, np.maximum(std, 1e-6)


S1_MEAN, S1_STD = load_stats("sen1_normalization.json", 8)
S2_MEAN, S2_STD = load_stats("sen2_normalization.json", 10)


# Dataset
class SatelliteDataset(Dataset):

    def __init__(self, filename):
        self.path = os.path.join(DATA_DIR, filename)

        with h5py.File(self.path, "r") as f:
            self.length = len(f["label"])

        self.file = None

    def __len__(self):
        return self.length

    def __getitem__(self, idx):

        if self.file is None:
            self.file = h5py.File(self.path, "r")

        s1 = self.file["sen1"][idx].astype(np.float32)
        s2 = self.file["sen2"][idx].astype(np.float32)
        label = self.file["label"][idx]

        s1 = (s1 - S1_MEAN) / S1_STD
        s2 = (s2 - S2_MEAN) / S2_STD

        s1 = torch.from_numpy(s1.transpose(2, 0, 1))
        s2 = torch.from_numpy(s2.transpose(2, 0, 1))

        image = torch.cat([s1, s2], dim=0)

        label = torch.tensor(np.argmax(label), dtype=torch.long)

        return image, label


# Swin Transformer Architecture
class SwinModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = swin_t(weights=None)

        # Replace RGB input with 18 satellite channels
        old_conv = self.model.features[0][0]

        new_conv = nn.Conv2d(
            in_channels=18,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride
        )

        nn.init.kaiming_normal_(
            new_conv.weight,
            mode="fan_out",
            nonlinearity="relu"
        )

        self.model.features[0][0] = new_conv

        # Replace 1000-class output with 17 LCZ classes
        in_features = self.model.head.in_features
        self.model.head = nn.Linear(in_features, NUM_CLASSES)

    def forward(self, x):
        return self.model(x)


# Training and validation
def train_model():

    train_data = SatelliteDataset("training.h5")
    val_data = SatelliteDataset("validation.h5")

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = SwinModel().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    history = []
    best_f1 = -1

    for epoch in range(EPOCHS):

        start = time.time()
        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_acc = 100 * correct / total

        model.eval()

        val_loss = 0
        predictions = []
        actual = []

        with torch.inference_mode():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * labels.size(0)

                predictions.extend(outputs.argmax(1).cpu().numpy())
                actual.extend(labels.cpu().numpy())

        val_loss /= len(actual)

        val_acc = accuracy_score(actual, predictions) * 100

        precision = precision_score(
            actual, predictions,
            average="macro", zero_division=0
        ) * 100

        recall = recall_score(
            actual, predictions,
            average="macro", zero_division=0
        ) * 100

        f1 = f1_score(
            actual, predictions,
            average="macro", zero_division=0
        ) * 100

        epoch_time = (time.time() - start) / 60

        result = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
            "epoch_time_min": epoch_time
        }

        history.append(result)

        print(f"\nSwin Transformer - Epoch {epoch + 1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_acc:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.2f}%")
        print(f"Macro Precision: {precision:.2f}%")
        print(f"Macro Recall: {recall:.2f}%")
        print(f"Macro F1: {f1:.2f}%")
        print(f"Epoch Time: {epoch_time:.2f} min")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(
                model.state_dict(),
                os.path.join(OUTPUT_DIR, "SwinTransformer_best.pth")
            )

        with open(
            os.path.join(OUTPUT_DIR, "SwinTransformer_history.json"), "w"
        ) as f:
            json.dump(history, f, indent=4)

    print("\nSwin Transformer Training Completed!")
    print(f"Best Validation Macro F1: {best_f1:.2f}%")


if __name__ == "__main__":
    train_model()
