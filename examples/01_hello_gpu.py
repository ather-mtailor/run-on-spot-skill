# Example 1: Basic GPU check
# Just verifies the GPU works and saves a report.
#
# Try: /run-on-spot examples/01_hello_gpu.py --gpu T4 --after-run delete
# Or:  "Run the hello GPU example on a T4 and delete after"

import torch
import os
import json
from datetime import datetime

output_dir = os.path.expanduser("~/outputs")
os.makedirs(output_dir, exist_ok=True)

report = {
    "timestamp": datetime.now().isoformat(),
    "hostname": os.uname().nodename,
    "cuda_available": torch.cuda.is_available(),
    "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_mem / 1e9, 1) if torch.cuda.is_available() else 0,
    "pytorch_version": torch.__version__,
    "cuda_version": torch.version.cuda or "N/A",
}

print("=== GPU Report ===")
for k, v in report.items():
    print(f"  {k}: {v}")

report_path = os.path.join(output_dir, "gpu_report.json")
with open(report_path, "w") as f:
    json.dump(report, f, indent=2)

print(f"\nSaved to {report_path}")
