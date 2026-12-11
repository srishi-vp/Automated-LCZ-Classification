
import time
import torch
import numpy as np

from models.ts_seres2former import TSSERes2Former
from models.chromaformer import ChromaFormer

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

WARMUP = 10
RUNS = 100

print("Device:", DEVICE)

# Create sample inputs (batch size 1)
sen1 = torch.randn(1, 8, 32, 32).to(DEVICE)
sen2 = torch.randn(1, 10, 32, 32).to(DEVICE)

# Initialize models
ts_model = TSSERes2Former(num_classes=17).to(DEVICE)
chroma_model = ChromaFormer(num_classes=17).to(DEVICE)

# Load actual checkpoints
ts_checkpoint = torch.load(
    "outputs/TS_SERes2Former_latest.pth",
    map_location=DEVICE,
    weights_only=False
)

chroma_checkpoint = torch.load(
    "outputs/ChromaFormer_best.pth",
    map_location=DEVICE,
    weights_only=False
)

# Support either raw state_dict or checkpoint dictionary
def load_weights(model, checkpoint):
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
        else:
            state = checkpoint
    else:
        state = checkpoint

    model.load_state_dict(state)

load_weights(ts_model, ts_checkpoint)
load_weights(chroma_model, chroma_checkpoint)

def benchmark(model, forward_fn):
    model.eval()
    times = []

    with torch.inference_mode():
        for _ in range(WARMUP):
            forward_fn()

        if DEVICE.type == "mps":
            torch.mps.synchronize()

        for _ in range(RUNS):
            if DEVICE.type == "mps":
                torch.mps.synchronize()

            start = time.perf_counter()
            forward_fn()

            if DEVICE.type == "mps":
                torch.mps.synchronize()

            times.append((time.perf_counter() - start) * 1000)

    return np.mean(times), np.std(times)

print("\nBenchmarking TS-SE-Res2Former...")
ts_mean, ts_std = benchmark(
    ts_model,
    lambda: ts_model(sen1, sen2)
)

print("Benchmarking ChromaFormer...")
combined = torch.cat([sen1, sen2], dim=1)

chroma_mean, chroma_std = benchmark(
    chroma_model,
    lambda: chroma_model(combined)
)

print("\n" + "=" * 55)
print("FINAL INFERENCE TIME COMPARISON")
print("=" * 55)
print(f"{'Metric':<30}{'TS-SE-Res2Former':>15}{'ChromaFormer':>15}")
print("-" * 60)
print(f"{'Inference Time (ms/image)':<30}{ts_mean:>15.2f}{chroma_mean:>15.2f}")
print(f"{'Standard Deviation (ms)':<30}{ts_std:>15.2f}{chroma_std:>15.2f}")
print("=" * 60)
