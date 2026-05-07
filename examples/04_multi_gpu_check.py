# Example 4: Multi-GPU check
# Verifies all GPUs are visible and tests data parallel.
#
# Try: /run-on-spot examples/04_multi_gpu_check.py --gpu A100 --gpu-count 4 --sync-back ~/outputs
# Or:  "Run the multi-GPU check on 4 A100s and bring back results"

import torch
import torch.nn as nn
import os
import json

output_dir = os.path.expanduser("~/outputs")
os.makedirs(output_dir, exist_ok=True)

gpu_count = torch.cuda.device_count()
print(f"GPUs visible: {gpu_count}")

gpus = []
for i in range(gpu_count):
    props = torch.cuda.get_device_properties(i)
    gpu = {
        "index": i,
        "name": props.name,
        "memory_gb": round(props.total_mem / 1e9, 1),
        "compute_capability": f"{props.major}.{props.minor}",
    }
    gpus.append(gpu)
    print(f"  GPU {i}: {gpu['name']} ({gpu['memory_gb']} GB, CC {gpu['compute_capability']})")

# Test DataParallel if multiple GPUs
if gpu_count > 1:
    print(f"\nTesting DataParallel across {gpu_count} GPUs...")
    model = nn.Linear(1024, 1024).cuda()
    model = nn.DataParallel(model)
    x = torch.randn(256, 1024).cuda()
    y = model(x)
    print(f"  Input: {x.shape} | Output: {y.shape} | Success!")
else:
    print("\nSingle GPU — skipping DataParallel test.")

report = {"gpu_count": gpu_count, "gpus": gpus}
report_path = os.path.join(output_dir, "multi_gpu_report.json")
with open(report_path, "w") as f:
    json.dump(report, f, indent=2)

print(f"\nSaved to {report_path}")
