
import torch
from torch.utils.data import DataLoader

from data.preprocessing.dataset import So2SatDataset


def test_split(split):
    print(f"\nTesting {split} dataset...")

    dataset = So2SatDataset(split=split)

    print("Total samples:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    batch = next(iter(loader))

    sen1 = batch["sen1"]
    sen2 = batch["sen2"]
    labels = batch["label"]

    print("Sentinel-1:", sen1.shape)
    print("Sentinel-2:", sen2.shape)
    print("Labels:", labels.shape)

    assert sen1.shape == (4, 8, 32, 32)
    assert sen2.shape == (4, 10, 32, 32)
    assert labels.shape == (4,)

    assert torch.isfinite(sen1).all()
    assert torch.isfinite(sen2).all()

    assert labels.min() >= 0
    assert labels.max() < 17

    print("PASSED:", split)

    dataset.close()


def main():
    for split in ["training", "validation", "testing"]:
        test_split(split)

    print("\nAll dataset split tests PASSED!")


if __name__ == "__main__":
    main()
