# make.py
import os

# --- edit only if needed ---
ell_list = [0.02, 0.04, 0.06, 0.08, 0.1, 0.13, 0.15, 0.17, 0.21]
num_gpus = 4
python_cmd = "python"  # or "python3"
script = "hyperparametertuning.py"
log_dir = "logs"
runfile = "run.sh"
# ---------------------------

os.makedirs(log_dir, exist_ok=True)

lines = []
lines.append("#!/usr/bin/env bash")
lines.append("set -euo pipefail")
lines.append('export CUDA_DEVICE_ORDER=PCI_BUS_ID')
lines.append(f"mkdir -p {log_dir}")
lines.append('trap \'echo; echo "Stopping all background jobs..."; kill 0\' SIGINT SIGTERM')
lines.append("")

# Assign jobs round-robin across GPUs and run all in parallel
for i, ell in enumerate(ell_list):
    gpu = i % num_gpus
    log_name = f"user_ratio_{str(ell).replace('.', 'p')}.log"
    cmd = (
        f"CUDA_VISIBLE_DEVICES={gpu} "
        f"PYTHONUNBUFFERED=1 "
        f"{python_cmd} {script} --user_ratio {ell} "
        f"> {log_dir}/{log_name} 2>&1 &"
    )
    lines.append(cmd)

lines.append("")
lines.append("wait")
lines.append('echo "All jobs finished."')
lines.append("")

with open(runfile, "w") as f:
    f.write("\n".join(lines))

# Make run.sh executable
os.chmod(runfile, 0o755)

# (Optional) print a small placement summary
assign = {g: [] for g in range(num_gpus)}
for i, ell in enumerate(ell_list):
    assign[i % num_gpus].append(ell)
print(f"Wrote {runfile}. GPU assignment:")
for g, els in assign.items():
    print(f"  GPU {g}: {els}")
