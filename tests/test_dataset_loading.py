
import torch
from torch.utils.data import DataLoader

from data.preprocessing.dataset import So2SatDataset


def main():

    dataset = So2SatDataset(split="training")

    print("Total training samples:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    batch = next(iter(loader))

    print("Sentinel-1 shape:", batch["sen1"].shape)
    print("Sentinel-2 shape:", batch["sen2"].shape)
    print("Labels shape:", batch["label"].shape)
    print("Labels:", batch["label"])

    assert batch["sen1"].shape == (4, 8, 32, 32)
    assert batch["sen2"].shape == (4, 10, 32, 32)
    assert batch["label"].shape == (4,)
    assert torch.isfinite(batch["sen1"]).all()
    assert torch.isfinite(batch["sen2"]).all()

    assert batch["label"].min() >= 0
    assert batch["label"].max() < 17

    dataset.close()

    print("\nDataset loading test PASSED!")


if __name__ == "__main__":
    main()
