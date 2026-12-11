
import torch
from torch.utils.data import DataLoader

from data.preprocessing.dataset import So2SatDataset
from models.ts_seres2former import TSSERes2Former
from models.chromaformer import ChromaFormer

def main():

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("Device:", device)

    dataset = So2SatDataset(split="training")
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    batch = next(iter(loader))

    sen1 = batch["sen1"].to(device)
    sen2 = batch["sen2"].to(device)
    labels = batch["label"].to(device)

    # Model 1: TS_SERes2Former
    print("\nTesting TS_SERes2Former...")
    model1 = TSSERes2Former(num_classes=17).to(device)
    model1.eval()

    with torch.no_grad():
        output1 = model1(sen1, sen2)

    print("Output:", output1.shape)
    assert output1.shape == (2, 17)
    print("TS_SERes2Former PASSED")

    # Model 2: ChromaFormer
    print("\nTesting ChromaFormer...")
    model2 = ChromaFormer(in_channels=18, num_classes=17).to(device)
    model2.eval()

    combined = torch.cat([sen1, sen2], dim=1)

    with torch.no_grad():
        output2 = model2(combined)

    print("Output:", output2.shape)
    assert output2.shape == (2, 17)
    print("ChromaFormer PASSED")

    print("\nActual labels:", labels)
    print("\nALL MODEL INTEGRATION TESTS PASSED!")

    dataset.close()


if __name__ == "__main__":
    main()
