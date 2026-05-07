#!/bin/bash
# Example 5: Custom shell script
# Prints system info, handles both GPU and CPU-only VMs.
# Shows that the skill works with any script, not just Python.
#
# Try: /run-on-spot examples/05_custom_setup.sh --vm A100 --sync-back ~/outputs
# Or:  /run-on-spot examples/05_custom_setup.sh --vm D4 --sync-back ~/outputs
# Or:  "Run the system info script on a D4 and bring back the report"

mkdir -p ~/outputs

echo "=== System Info ==="
echo "Hostname: $(hostname)"
echo "OS: $(cat /etc/os-release | grep PRETTY_NAME | cut -d'"' -f2)"
echo "CPU: $(nproc) cores"
echo "RAM: $(free -h | awk '/Mem:/{print $2}')"
echo "Disk: $(df -h / | awk 'NR==2{print $4}') free"
echo ""

echo "=== GPU Info ==="
if command -v nvidia-smi &>/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "No GPU detected (CPU-only VM)"
fi
echo ""

echo "=== Python ==="
python3 --version 2>/dev/null || echo "Python3 not installed"
python3 -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')" 2>/dev/null || echo "PyTorch not installed"
echo ""

echo "=== Saving system report ==="
{
  echo "hostname: $(hostname)"
  echo "os: $(cat /etc/os-release | grep PRETTY_NAME | cut -d'"' -f2)"
  echo "cpus: $(nproc)"
  echo "ram: $(free -h | awk '/Mem:/{print $2}')"
  echo "disk_free: $(df -h / | awk 'NR==2{print $4}')"
  if command -v nvidia-smi &>/dev/null; then
    echo "gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    echo "gpu_memory: $(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)"
  else
    echo "gpu: none"
    echo "gpu_memory: none"
  fi
  python3 -c "import torch; print(f'pytorch: {torch.__version__}')" 2>/dev/null || echo "pytorch: not installed"
  python3 -c "import torch; print(f'cuda: {torch.version.cuda}')" 2>/dev/null || echo "cuda: not available"
} > ~/outputs/system_report.txt

echo "Done. Report saved to ~/outputs/system_report.txt"
