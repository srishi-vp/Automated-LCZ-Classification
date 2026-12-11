
import json
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "v4"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

BATCH_SIZE = 256
NUM_CLASSES = 17


def calculate_statistics(file_path, sensor_name):
    """Calculate channel-wise statistics using training data only."""

    channel_sum = None
    channel_squared_sum = None
    pixel_count = 0

    with h5py.File(file_path, "r") as h5:
        dataset = h5[sensor_name]

        for start in range(0, len(dataset), BATCH_SIZE):
            batch = np.asarray(
                dataset[start:start + BATCH_SIZE],
                dtype=np.float64
            )

            if not np.isfinite(batch).all():
                raise ValueError(f"Invalid values found in {sensor_name}")

            batch_sum = batch.sum(axis=(0, 1, 2))
            batch_squared_sum = np.square(batch).sum(axis=(0, 1, 2))

            if channel_sum is None:
                channel_sum = np.zeros_like(batch_sum)
                channel_squared_sum = np.zeros_like(batch_squared_sum)

            channel_sum += batch_sum
            channel_squared_sum += batch_squared_sum

            pixel_count += batch.shape[0] * batch.shape[1] * batch.shape[2]

    mean = channel_sum / pixel_count
    variance = np.maximum(
        channel_squared_sum / pixel_count - mean ** 2, 0
    )
    std = np.sqrt(variance)
    std[std == 0] = 1.0

    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "pixel_count": int(pixel_count),
        "sensor": sensor_name
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    training_file = DATA_DIR / "training.h5"

    if not training_file.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {training_file}"
        )

    for sensor in ["sen1", "sen2"]:
        print(f"\nProcessing {sensor}...")

        stats = calculate_statistics(training_file, sensor)

        output_file = OUTPUT_DIR / f"{sensor}_normalization.json"

        with open(output_file, "w") as f:
            json.dump(stats, f, indent=4)

        print("Mean:", stats["mean"])
        print("Std:", stats["std"])
        print("Saved:", output_file)

    print("\nPreprocessing statistics completed!")


if __name__ == "__main__":
    main()
