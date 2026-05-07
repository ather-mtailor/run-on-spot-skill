---
description: Run any Python script, training job, or command on a cloud GPU spot instance. Handles VM provisioning, environment setup, script execution, data sync, and VM lifecycle. Use when someone asks to run a script on GPU, launch a training job, spin up a GPU VM, run code on cloud, or execute anything on a spot instance.
argument-hint: "train.py --gpu A100 --after-run stop"
---

# Run on Spot

Run any script or command on a cloud GPU spot instance via SkyPilot. Handles everything from provisioning to cleanup.

## Prerequisites (Auto-check)

Run these checks before anything else. Fix automatically where possible, prompt the user only when human input is needed.

**Step 0a: SkyPilot installed?**
```bash
which sky
```
If not found:
```bash
pip install "skypilot-nightly[azure]"
```

**Step 0b: Cloud credentials?**
```bash
sky check azure
```
If fails, show the output and ask user to follow instructions. Do NOT run `az login` — `sky check` handles the guidance.

**Step 0c: VS Code port conflict?**
VS Code often takes port 46580 (SkyPilot default). Check and fix:
```bash
lsof -i :46580 2>/dev/null | head -3
```
If occupied, configure SkyPilot to use 46581:
```bash
python3 -c "
import yaml, os
cfg_path = os.path.expanduser('~/.sky/config.yaml')
cfg = yaml.safe_load(open(cfg_path)) if os.path.exists(cfg_path) else {}
cfg.setdefault('api_server', {})['endpoint'] = 'http://127.0.0.1:46581'
with open(cfg_path, 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
print('Set SkyPilot API server endpoint to http://127.0.0.1:46581')
"
sky api start 2>&1 | tail -5
```
Do this ONCE at the start.

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `script` | (required) | Python script, bash command, or shell script to run |
| `--vm` | Standard_NC24ads_A100_v4 | Azure VM size. Accepts full name or shorthand (see table below) |
| `--gpu` | (alternative to --vm) | GPU shorthand: A100, T4, etc. Claude picks the right VM size |
| `--gpu-count` | 1 | Number of GPUs (when using --gpu) |
| `--cloud` | azure | Cloud provider: azure, aws, gcp |
| `--name` | auto-generated | Cluster name (for SSH, resume, etc.) |
| `--disk` | 256 | Disk size in GB |
| `--env` | (auto-detect) | Path to environment.yml, requirements.txt, or existing conda env name |
| `--workdir` | current directory | Directory to copy to the VM |
| `--sync-back` | none | Path(s) on VM to sync back to local after run |
| `--after-run` | keep | `keep` (running, SSH anytime) or `delete` (destroy everything). Note: `sky stop` does NOT work for spot VMs on Azure. |
| `--spot` | true | Always spot. This is not configurable — we only use spot instances |
| `--autostop` | none | Auto-stop after N minutes of idle (e.g., `--autostop 60`) |

**Users can specify either `--vm` (exact Azure size) or `--gpu` (shorthand).** If they say `--vm Standard_D4s_v5`, use that directly. If they say `--gpu A100`, pick the right VM size.

### VM sizes we commonly use

| User says | Azure VM Size | GPUs | vCPUs | RAM | Use for |
|-----------|--------------|------|-------|-----|---------|
| "A100" | Standard_NC24ads_A100_v4 | 1x A100 80GB | 24 | 220 GB | Training (default) |
| "T4" | Standard_NC4as_T4_v3 | 1x T4 16GB | 4 | 28 GB | Small training, inference |
| "D4" or "D4 v5" | Standard_D4s_v5 | none | 4 | 16 GB | CPU testing, data prep |
| "D8" or "D8 v5" | Standard_D8s_v5 | none | 8 | 32 GB | CPU testing, larger data |
| "D16" or "D16 v5" | Standard_D16s_v5 | none | 16 | 64 GB | Larger CPU jobs |
| "D32" or "D32 v5" | Standard_D32s_v5 | none | 32 | 128 GB | Heavy CPU jobs |

**Users don't need to remember exact Azure names.** Accept any of these forms and map to the right VM:
- Exact: `Standard_NC24ads_A100_v4`
- Short: `A100`, `T4`, `D4`, `D8`
- Casual: `D4 v5`, `D8 v5`, `A100 80GB`
- Natural: "an A100", "a D4", "4 core CPU VM", "small GPU"

When generating the SkyPilot YAML:
- If user gives an exact Azure VM name, use it directly in `resources.instance_type`
- If user gives a shorthand or casual name, map to the right Azure VM size using the table above
- If user says `--gpu`, use it in `resources.accelerators`
- If nothing specified, default to A100
- For CPU-only VMs (D-series), omit the `accelerators` field entirely

```yaml
# GPU VM example
resources:
  cloud: azure
  accelerators: A100-80GB:1
  use_spot: true

# Exact VM size example
resources:
  cloud: azure
  instance_type: Standard_D4s_v5
  use_spot: true

# CPU-only VM (no accelerators field)
resources:
  cloud: azure
  cpus: 4
  memory: 16
  use_spot: true
```

## Steps

### 1. Understand the Request

From the user's message, figure out:
- What to run (script path, command, training job)
- GPU requirements (default A100-80GB)
- Environment needs (conda yml, requirements.txt, or reuse existing)
- Data sync needs (bring anything back?)
- VM lifecycle (keep/stop/delete after run)

If anything critical is unclear, ask. For optional params, use defaults.

### 1b. Figure Out What Files to Copy

**Don't just copy the script — copy everything it needs to run.** Before generating the SkyPilot YAML, analyze the script and its dependencies:

1. **Read the script** and look for:
   - `import` statements — find local modules (not pip packages)
   - `open()`, `load()`, file paths — config files, data files, weight files
   - `argparse` or config references — YAML configs, JSON configs
   - Relative paths — anything like `./configs/`, `../utils/`, `./data/`

2. **Walk the import tree** — if the script imports `from models.unet import UNet`, then `models/unet.py` (and anything it imports) must be copied too.

3. **Check for config files** — training scripts often load `configs/*.yaml`, `.env`, `*.json`. Include them.

4. **Set `workdir` intelligently:**
   - If the script lives in a project with a clear root (has `setup.py`, `pyproject.toml`, `requirements.txt`, or `.git`), use that project root as workdir — this copies everything the script needs.
   - If the script is standalone with no local imports, just copy the script file.
   - If the project is huge (>1 GB), ask the user what to include or use SkyPilot `file_mounts` for specific paths instead of copying the whole tree.

5. **Watch for large files** — don't blindly copy datasets, checkpoints, or model weights in workdir. These should be downloaded on the VM or mounted from cloud storage. Warn the user if workdir is large.

**Example:** User says "Run src/train.py on A100"
- Read `src/train.py` → imports `from models.resnet import ResNet`, loads `configs/train.yaml`
- Set `workdir: .` (project root) so `src/`, `models/`, `configs/` all get copied
- Don't copy `data/` or `checkpoints/` — those are too large, download on VM instead

### 2. Check for Existing Clusters

```bash
sky status
```

**IMPORTANT: ALWAYS check the output of `sky status` for ANY existing clusters before doing anything else. This is mandatory — do not skip this step.**

**If ANY cluster exists (STOPPED, UP, or otherwise) — ask the user FIRST, before asking about VM type, GPU, or anything else:**

> "I see an existing cluster `CLUSTER_NAME` (status: STOPPED/UP, VM type: X). Do you want to:
> 1. Reuse it (fastest — keeps existing env and data)
> 2. Delete it and start fresh
> 3. Create a separate new cluster"

**Wait for their answer before proceeding.** If they say reuse, skip ALL VM selection questions — the VM already exists. Go straight to running their script via `sky exec`.

**Never ask about VM type, GPU, or disk size if the user chose to reuse an existing cluster.** Those questions only matter when creating a new one.

**If a cluster is STOPPED and user wants to reuse:**
```bash
sky start CLUSTER_NAME -y
sky exec CLUSTER_NAME "COMMAND"
```

**If a cluster is RUNNING and user wants to reuse:**
```bash
sky exec CLUSTER_NAME "COMMAND"
```

**If user wants a new cluster (or no clusters exist):**
Then ask about VM type, GPU, etc. and create a new one.

### 3. Environment Setup

**First, if the user says "use my local conda env" or "copy my env", check the OS:**

```bash
uname -ms
```

If the local machine is macOS ARM (`Darwin arm64`) and the spot VM is Linux x86_64, **you cannot copy the conda env directly** — compiled binaries are platform-specific. Tell the user:

> "Your Mac uses ARM (Apple Silicon) but the spot VM runs Linux x86_64 — conda envs can't be copied across architectures. I'll export your env to environment.yml and recreate it on the VM instead."

Then export and use the yml:
```bash
conda activate <their_env_name>
conda env export --no-builds > /tmp/environment.yml
```

The `--no-builds` flag strips platform-specific build strings so it works cross-platform.

**Then decide based on what's available:**

**a) `environment.yml` provided (or exported above):**
```bash
conda env create -f environment.yml
conda activate <env_name_from_yml>
```

**b) `requirements.txt` provided:**
```bash
conda create -n env python=3.10 -y
conda activate env
pip install -r requirements.txt
```

**c) User says "use existing env" or resuming a stopped VM:**
```bash
conda env list
conda activate <env_name>
```
ALWAYS check for existing envs on resumed VMs before creating new ones.

**d) Nothing specified:**
Auto-detect in this order:
1. Look for `environment.yml` or `requirements.txt` in the workdir
2. Check if `environment.yml` exists in the repo root (default env with PyTorch + common ML packages)
3. If nothing found, create a default env anyway:
```bash
conda create -n default python=3.10 -y
conda activate default
pip install torch torchvision numpy opencv-python tqdm
```

**ALWAYS create a conda env.** Even for shell scripts or simple tasks — the user expects a working Python environment on every VM. Never skip env setup.

**e) User provides a setup command:**
Run it as-is in the setup phase.

### 4. Generate SkyPilot YAML

Create `skypilot_run.yml`:

```yaml
name: CLUSTER_NAME

resources:
  cloud: CLOUD
  accelerators: GPU_TYPE:GPU_COUNT
  use_spot: USE_SPOT
  disk_size: DISK_SIZE

num_nodes: 1

workdir: WORKDIR

setup: |
  ENVIRONMENT_SETUP

run: |
  SCRIPT_COMMAND
```

Show the YAML to the user for confirmation before launching.

### 5. Launch

**Auto-name the cluster** using the OS username to avoid multi-user conflicts:
```bash
# Get username for cluster naming
whoami  # e.g., "ather"
```
Default name: `<username>-<script_name>` (e.g., `ather-train`). If `--name` provided, use that instead.

**Default: `sky launch` (no controller)**
```bash
sky launch skypilot_run.yml -y --cluster CLUSTER_NAME
```
This is the default. No controller VM. VM stays running until you `sky down` it or Azure preempts.

**IMPORTANT: `sky stop` does NOT work for spot VMs on Azure.** Azure does not allow stopping spot instances — only deleting them. The only options after launch are `keep running` or `sky down` (delete everything).

**Run a command on an existing cluster:**
```bash
sky exec CLUSTER_NAME "COMMAND"
```

**Only use `sky jobs launch` if the user explicitly asks for spot recovery:**
```bash
sky jobs launch skypilot_run.yml -y
```
Creates a controller VM (~$0.05/hr) that monitors the job. If Azure preempts, the controller re-launches a new VM and re-runs setup + script from scratch.

**When to recommend each:**
- Interactive work, debugging, short runs → `sky launch` (default)
- Long training (24h+) where spot recovery matters → `sky jobs launch` (only if user asks)

### 6. Print SSH Details

After launch, always print:
```bash
sky status --ip CLUSTER_NAME
```

Tell the user:
```
VM is ready.
  SSH:      ssh CLUSTER_NAME
  Status:   sky status
  Tear down: sky down CLUSTER_NAME -y
```
Note: SkyPilot auto-adds the cluster to `~/.ssh/config`. Use `ssh CLUSTER_NAME` directly — NOT `sky ssh`.

### 7. Monitor

Stream logs:
```bash
sky logs CLUSTER_NAME
```

For managed spot jobs:
```bash
sky jobs logs JOB_ID
```

Report progress to the user periodically if it's a long-running job.

### 8. Sync Results Back

If `--sync-back` was specified or user asked to bring data back:

```bash
# Specific path
sky rsync CLUSTER_NAME:REMOTE_PATH LOCAL_PATH

# Examples
sky rsync my-run:/home/user/checkpoints ./checkpoints
sky rsync my-run:/home/user/output ./output
```

Always confirm what was synced:
```bash
ls -lh LOCAL_PATH
```

### 9. VM Lifecycle

Based on `--after-run`:

**`keep`** (default) — Leave running. Print SSH details + cost warning.
```
VM running. SSH: ssh CLUSTER_NAME
Cost: ~$X.XX/hour. Delete when done: sky down CLUSTER_NAME -y
```

**`delete`** — Destroy everything immediately.
```bash
sky down CLUSTER_NAME -y
```

**NOTE: There is no "stop" option for spot VMs on Azure.** Azure does not allow stopping/pausing spot instances. The VM either stays running or gets deleted. `sky stop` will fail with "Stopping spot instances is currently not supported on Azure."
```
VM and disk deleted. All data gone.
```

## Quick Reference Commands

For the user or team to run independently (no Claude needed):

```bash
# List all clusters
sky status

# SSH into a cluster (auto-added to ~/.ssh/config by SkyPilot)
ssh my-cluster

# Run a command on existing cluster
sky exec my-cluster "python train.py"

# Delete a cluster (no stop/pause for spot VMs on Azure)
sky down my-cluster -y

# Check logs
sky logs my-cluster

# Sync files from cluster
sky rsync my-cluster:/remote/path ./local/path
```

## VM Reference

| Shorthand | Azure VM Size | GPUs | vCPUs | RAM | Spot ~$/hr |
|-----------|--------------|------|-------|-----|------------|
| A100 | Standard_NC24ads_A100_v4 | 1x A100 80GB | 24 | 220 GB | ~$1.50 |
| T4 | Standard_NC4as_T4_v3 | 1x T4 16GB | 4 | 28 GB | ~$0.15 |
| D4 | Standard_D4s_v5 | none (CPU) | 4 | 16 GB | ~$0.05 |
| D8 | Standard_D8s_v5 | none (CPU) | 8 | 32 GB | ~$0.10 |

You can also pass any Azure VM size directly: `--vm Standard_NC16as_T4_v3`, `--vm Standard_D32s_v5`, etc.

## Spot Preemption & Disk Survival

| Scenario | VM | Disk/SSD | Data |
|----------|-----|---------|------|
| VM running, you `sky down` | Deleted | Deleted | Gone |
| Azure preempts (`sky launch`) | Deallocated | **Kept** | Safe — `sky start` to resume |
| Azure preempts (`sky jobs launch`) | Controller re-launches new VM | Fresh disk | Re-runs setup from scratch |
| You try `sky stop` manually | **Fails** | N/A | SkyPilot CLI limitation |

**SkyPilot sets Azure eviction policy to `Deallocate`.** If Azure preempts, the disk survives. The user can `sky start` when capacity is available — conda envs, data, checkpoints all intact.

**`sky stop` (manual) fails** — SkyPilot CLI doesn't support manually stopping spot VMs, even though Azure supports it. This is a SkyPilot limitation, not Azure.

**If you need data to survive preemption:**
- Use `sky jobs launch` for auto-recovery (re-runs setup + script)
- Save checkpoints periodically to cloud storage (Azure Blob, S3)
- Save checkpoints periodically to cloud storage (Azure Blob) so progress survives preemption

## Multi-User

Each person's SkyPilot runs independently — clusters are tied to whoever launched them.

- Each user sees only their own clusters in `sky status`
- Cluster names should include the user's name: `ather-train`, `jordan-eval`
- Two people cannot accidentally attach each other's disks
- SSH access can be shared by sharing the cluster name (both need SkyPilot configured)

**The skill auto-names clusters using the OS username** to avoid conflicts. If the user provides `--name`, it uses that instead.

## Notes

- **Always spot** — ~60-70% cheaper. VMs can be preempted but disk survives (Azure `Deallocate` policy).
- **If preempted** — `sky start` to resume with same disk. Manual `sky stop` doesn't work (SkyPilot CLI limitation).
- **`ssh CLUSTER_NAME`** works from any terminal (SkyPilot adds to ~/.ssh/config). Share the cluster name with teammates.
- **`sky exec`** also works to run commands on existing clusters.
- **`sky exec`** runs commands on existing clusters without re-running setup.
- **Autostop** prevents forgotten VMs — always recommend `--autostop 60` for interactive sessions.
- **`sky status`** shows all clusters, their state, cost, and launch time.
