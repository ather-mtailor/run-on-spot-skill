# Example 2: GPU benchmark
# Runs matrix multiplications on GPU, measures speed, saves results.
#
# Try: /run-on-spot examples/02_matrix_benchmark.py --gpu A100 --sync-back ~/outputs
# Or:  "Run the benchmark on an A100 and bring back the results"

import torch
import time
import json
import os

output_dir = os.path.expanduser("~/outputs")
os.makedirs(output_dir, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

sizes = [1024, 2048, 4096, 8192]
results = []

for size in sizes:
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # Warmup
    if device == "cuda":
        torch.cuda.synchronize()
    _ = a @ b
    if device == "cuda":
        torch.cuda.synchronize()

    # Benchmark
    start = time.time()
    for _ in range(10):
        c = a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.time() - start) / 10

    tflops = (2 * size**3) / elapsed / 1e12
    result = {"size": size, "time_ms": round(elapsed * 1000, 2), "tflops": round(tflops, 2)}
    results.append(result)
    print(f"  {size}x{size}: {result['time_ms']}ms ({result['tflops']} TFLOPS)")

report = {
    "device": device,
    "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
    "benchmarks": results,
}

report_path = os.path.join(output_dir, "benchmark.json")
with open(report_path, "w") as f:
    json.dump(report, f, indent=2)

print(f"\nSaved to {report_path}")
