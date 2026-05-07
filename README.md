# run-on-spot-skill

A Claude Code skill that runs your scripts on cloud GPU spot instances. Tell Claude what you want to run and it handles provisioning, setup, execution, and cleanup.

The skill lives at `.claude/skills/run-on-spot/`. Copy it into your project's `.claude/skills/` folder and restart Claude Code.

---

## First time setup

1. Clone this repo or copy `.claude/skills/run-on-spot/` into your project
2. Start Claude Code in your project directory
3. The skill auto-installs SkyPilot and checks Azure credentials on first run

---

## Running a script

### Slash command

```
/run-on-spot examples/01_hello_gpu.py
```

### Plain English

```
Run examples/01_hello_gpu.py on a spot GPU
```

Both do the same thing. Claude reads the skill, provisions a spot A100, copies your script, runs it, and reports back.

---

## Choosing a VM

Default is A100. You can specify anything.

### GPU machines

```
/run-on-spot examples/02_matrix_benchmark.py --vm A100
/run-on-spot examples/03_train_mnist.py --vm T4
/run-on-spot examples/04_multi_gpu_check.py --gpu A100 --gpu-count 4
```

Or just say:
- "Run the benchmark on an A100"
- "Train MNIST on a T4"
- "Check multi-GPU on 4 A100s"

### CPU-only machines (no GPU)

```
/run-on-spot examples/05_custom_setup.sh --vm D4
/run-on-spot examples/01_hello_gpu.py --vm D8 v5
```

Or:
- "Run the setup script on a D4 — no GPU needed"
- "Launch a D8 for testing"

### Exact Azure VM names

If you know the exact size:
```
/run-on-spot examples/02_matrix_benchmark.py --vm Standard_NC24ads_A100_v4
/run-on-spot examples/05_custom_setup.sh --vm Standard_D4s_v5
```

### Quick reference

| You say | What you get | GPUs | vCPUs | RAM |
|---------|-------------|------|-------|-----|
| A100 | Standard_NC24ads_A100_v4 | 1x A100 80GB | 24 | 220 GB |
| T4 | Standard_NC4as_T4_v3 | 1x T4 16GB | 4 | 28 GB |
| D4 or D4 v5 | Standard_D4s_v5 | none | 4 | 16 GB |
| D8 or D8 v5 | Standard_D8s_v5 | none | 8 | 32 GB |

---

## Setting up the Python environment

Claude figures out what your script needs. You can also tell it explicitly.

### From environment.yml

This repo includes `environment.yml` — a default conda env with PyTorch and common ML packages (numpy, opencv, scipy, matplotlib, etc.).

```
/run-on-spot train.py --env environment.yml
```

Or: "Run train.py, use environment.yml for the environment"

### From requirements.txt

```
/run-on-spot train.py --env requirements.txt
```

Claude creates a fresh conda env and installs everything.

### Reuse an existing env on a stopped VM

If you previously ran something and stopped the VM, your conda env is still there:

```
Resume my-cluster and run experiment2.py with the existing env
```

Claude checks what envs exist on the VM and reuses them. No reinstalling.

### Let Claude figure it out

If your project has `requirements.txt` or `environment.yml` in the root, Claude finds it automatically. If not, it creates a minimal env with PyTorch.

### Can I copy my Mac conda env to the VM?

No — Mac (ARM) and Linux (x86_64) have different compiled binaries. Claude detects this automatically and tells you. It'll export your env to `environment.yml` with `--no-builds` and recreate it on the VM.

The included `environment.yml` is cross-platform (no build strings) so it works on any VM.

---

## Running scripts

### Single script

```
/run-on-spot examples/01_hello_gpu.py
```

### Script on a specific VM

```
/run-on-spot examples/02_matrix_benchmark.py --vm T4
```

### With a specific environment

```
/run-on-spot examples/03_train_mnist.py --env environment.yml --vm A100
```

### Shell script

```
/run-on-spot examples/05_custom_setup.sh --vm A100
```

Works with any executable, not just Python.

### Your own project scripts

When you point to a script in your project, Claude reads it, traces the imports, and copies everything it needs to the VM. For example if your `train.py` imports from `models/` and loads `configs/train.yaml`, Claude detects that and copies the whole project — not just the one file.

```
/run-on-spot my_project/train.py --vm A100
```

Or: "Run my_project/train.py on A100 with the environment from requirements.txt"

---

## Getting results back

Tell Claude what folder on the VM has your output:

```
/run-on-spot examples/02_matrix_benchmark.py --sync-back ~/outputs
/run-on-spot examples/03_train_mnist.py --sync-back ~/outputs
```

Or in plain English:
- "Run the benchmark and bring back the results"
- "Train MNIST and sync ~/outputs to my Mac"
- "Run my script and copy the output directory back here"

Claude asks where to save locally if you don't specify.

---

## What happens after your script finishes

| Option | What happens | Your data | Cost after |
|--------|-------------|-----------|------------|
| `--after-run keep` (default) | VM stays running | Safe — SSH in anytime | ~$1-3/hr compute |
| `--after-run delete` | VM + disk destroyed | Gone | $0 |

**There is no "stop/pause" for spot VMs on Azure.** The VM either stays running or gets deleted.

```
/run-on-spot examples/03_train_mnist.py --after-run keep      # default — leave running
/run-on-spot examples/01_hello_gpu.py --after-run delete      # done, clean up everything
```

Or: "Train MNIST and keep the VM running" / "Run it and delete after"

When you're done with a running VM: `sky down CLUSTER_NAME -y`

---

## Existing VMs and resuming work

The skill checks for existing VMs before creating new ones.

### If a VM is already running

Claude will ask:
> "Cluster 'ather-train' is already running. Run the script there or create a new one?"

### If no existing VM matches

Claude creates a new one.

### Checking your VMs manually

```bash
sky status    # list all your clusters and their state
```

---

## SSH access

After every launch, Claude prints SSH details:

```
VM is ready.
  SSH:      ssh ather-train
  Status:   sky status
  Tear down: sky down ather-train -y
```

SkyPilot auto-adds the cluster to `~/.ssh/config`. Just `ssh CLUSTER_NAME` from any terminal. You can also use `sky exec CLUSTER_NAME "command"` to run commands without SSH-ing in.

---

## Multi-user

Each person runs SkyPilot from their own Mac with their own Azure credentials. Clusters are isolated per user — you only see your own in `sky status`.

The skill auto-names clusters with your OS username (e.g., `ather-train`, `jordan-eval`) to avoid conflicts.

---

## Launch modes

### Default: `sky launch` (no controller)

```
/run-on-spot examples/03_train_mnist.py --vm A100
```

This is the default. No extra VMs. Supports `sky stop` / `sky start` to pause and resume with disk intact.

| Pros | Cons |
|------|------|
| No controller cost | If Azure preempts, VM + disk gone |
| Supports stop/start | No auto-recovery |
| SSH directly | |

### With controller: `sky jobs launch`

Ask for it explicitly: "Run train.py with spot recovery" or "Use managed job mode"

```
/run-on-spot examples/03_train_mnist.py --vm A100 --managed
```

Creates a small controller VM (~$0.05/hr) that watches your job. If Azure preempts, the controller launches a new VM and re-runs everything from scratch.

| Pros | Cons |
|------|------|
| Auto-recovers from preemption | Extra controller VM cost (~$0.05/hr) |
| Good for 24h+ runs | Re-runs setup on recovery (disk doesn't survive) |
| SSH works (through controller) | No stop/start |

### When to use which

- **Short runs, debugging, interactive** → default (`sky launch`)
- **Want to pause and resume later** → default + `sky stop` / `sky start`
- **Long training (24h+) where you can't afford to restart manually** → `sky jobs launch`

---

## Spot preemption

All VMs are spot instances (~60-70% cheaper). Azure can reclaim them anytime.

| What happened | VM | Disk | What to do |
|---|---|---|---|
| VM running, you `sky down` it | Deleted | Deleted | Run the skill again |
| Azure preempts the VM | Deallocated | **Kept** | `sky start` to resume (when capacity available) |
| You try `sky stop` manually | **Fails** | N/A | SkyPilot CLI limitation — doesn't support manual stop for spot VMs |

**Key insight:** SkyPilot sets Azure's eviction policy to `Deallocate` (not Delete). So if Azure preempts your VM, the **disk survives**. You can `sky start` to resume when spot capacity is available again — your conda env, data, and checkpoints will still be there.

**What doesn't work:** `sky stop` from the CLI — SkyPilot rejects this for spot VMs even though Azure supports it. This is a SkyPilot limitation.

**Workaround:** You can stop spot VMs manually through the [Azure Portal](https://portal.azure.com) → Virtual Machines → select your VM → Stop. Disk is preserved. Then `sky start CLUSTER_NAME` to resume from SkyPilot.

**Tips to protect long runs:**
- If Azure preempts, try `sky start` later — your disk is safe
- Save checkpoints periodically to cloud storage (Azure Blob) as extra insurance
- For critical 24h+ runs, use managed job mode (`sky jobs launch`) — auto-recovers from preemption

---

## Try it out

The `examples/` folder has ready-to-run scripts. All output goes to `~/outputs/`.

### Check if GPU works

```
/run-on-spot examples/01_hello_gpu.py --vm T4 --sync-back ~/outputs --after-run delete
```
Or: "Run the hello GPU example on T4, bring back results, delete after"

### Benchmark GPU speed

```
/run-on-spot examples/02_matrix_benchmark.py --vm A100 --sync-back ~/outputs
```
Or: "Benchmark an A100 and bring back the results"

### Train a small model (MNIST)

```
/run-on-spot examples/03_train_mnist.py --vm T4 --sync-back ~/outputs --after-run delete
```
Or: "Train MNIST on T4, sync the model back, delete the VM"

### Test multi-GPU

```
/run-on-spot examples/04_multi_gpu_check.py --gpu A100 --gpu-count 4 --sync-back ~/outputs
```
Or: "Check if 4 A100s work with DataParallel"

### Run a shell script

```
/run-on-spot examples/05_custom_setup.sh --vm A100 --sync-back ~/outputs --after-run stop
```
Or: "Run the system info script on A100, sync results, stop the VM"

---

## Managing VMs without Claude

Once a VM exists, you can use these directly in your terminal:

```bash
sky status                              # list all your VMs
ssh my-cluster                          # SSH in
sky exec my-cluster "python test.py"    # run a command
sky down my-cluster -y                  # delete VM (no stop/pause for spot on Azure)
sky rsync my-cluster:/path ./local      # copy files back
sky logs my-cluster                     # view logs
```

---

### Requirements

- Azure account
- SkyPilot (auto-installed by the skill)
