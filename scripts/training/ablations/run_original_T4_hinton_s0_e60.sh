#!/usr/bin/env bash
# Launcher as run in Nov 2026; paths refer to the pre-cleanup scratch layout.
set -euo pipefail
export OMP_NUM_THREADS=8
cd "$HOME/project_cpsc4900/cpsc4900_afo6"
base="$HOME/scratch_cpsc4900/cpsc4900_afo6"
py="$HOME/.conda/envs/openscene/bin/python"

for spec in 1e-3:0.001; do
  tag=${spec%:*}
  export START_LR=${spec#*:}
  run="student_kd_agreement_original_alpha0.50_lr${tag}_T4_hinton_s0_e60"
  run_dir="$base/$run"
  mkdir -p "$run_dir"

  if [[ -s "$run_dir/final_metrics.csv" ]]; then
    echo "Already evaluated: $run"
    cat "$run_dir/final_metrics.csv"
    continue
  fi

  "$py" -u - --run_name "$run" --epochs 60 --seed 0 \
    --alpha 0.50 --temperature 4.0 \
    --teacher_weights "$base/student_checkpoints/teacher_class_weights.pt" \
    --agreement_gated_kd <<'PY' 2>&1 | tee -a "$run_dir/train.log"
import os
import sys
from pathlib import Path

trainer = Path("scripts/training/train_minkunet_student.py").resolve()
source = trainer.read_text()
lr = float(os.environ["START_LR"])

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"Expected one match in trainer for {old!r}. Stopping.")
    return text.replace(old, new, 1)

source = replace_once(
    source,
    "torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)",
    f"torch.optim.Adam(model.parameters(), lr={lr!r})",
)
source = replace_once(source, "    torch.save(state, latest_ckpt_path)", """\
    snapshot = os.path.join(CHECKPOINT_DIR, f"epoch_{epoch:02d}.pt")
    torch.save({"epoch": epoch, "model_state_dict": state["model_state_dict"]},
               snapshot + ".tmp")
    os.replace(snapshot + ".tmp", snapshot)
    torch.save(state, latest_ckpt_path + ".tmp")
    os.replace(latest_ckpt_path + ".tmp", latest_ckpt_path)""")

print(f"Original RGB student | seed 0 | 60 epochs | T=4 | starting lr={lr}")
sys.path.insert(0, str(trainer.parent))
sys.argv[0] = str(trainer)
from functools import partial
from importlib import import_module

loss_module = import_module("src.losses.distillation_loss")
loss_module.distillation_loss = partial(
    loss_module.distillation_loss, hinton_kd=True
)
print("[loss] Hinton-style soft loss with agreement gating", flush=True)
exec(compile(source, str(trainer), "exec"),
     {"__name__": "__main__", "__file__": str(trainer)})
PY

  "$py" -u - "$run_dir" <<'PY' 2>&1 | tee "$run_dir/eval_final.txt"
import os
import random
import sys
from pathlib import Path

import MinkowskiEngine as ME
import torch
from src.datasets.scene_dataset import DistillationSceneDataset
from src.student.student_forward import student_forward
from src.student.student_mink_unet import SimpleStudentUNet

run_dir = Path(sys.argv[1])
raw = Path.cwd() / "openscene/scannet_3d"
cache = run_dir.parent / "precomputed_logits"
train = DistillationSceneDataset("train", str(raw), str(cache))
val = DistillationSceneDataset("val", str(raw), str(cache))
if (len(train), len(val)) != (1201, 312):
    raise RuntimeError(f"Unexpected split: {len(train)} train, {len(val)} val")

device = torch.device("cuda")
ckpt = torch.load(run_dir / "latest.pt", map_location="cpu")
if ckpt["epoch"] != 59:
    raise RuntimeError(f"Expected final epoch 59, found {ckpt['epoch']}")

model = SimpleStudentUNet(in_channels=3, D=3).to(device)
model.load_state_dict(ckpt["model_state_dict"])
with torch.no_grad():
    model.train()
    for layer in model.modules():
        if isinstance(layer, ME.MinkowskiBatchNorm):
            layer.bn.reset_running_stats()
            layer.bn.momentum = None
    for n, i in enumerate(random.Random(0).sample(range(len(train)), 300), 1):
        scene = train[i]
        student_forward(model, scene["xyz"], scene["rgb"], device)
        if n % 100 == 0:
            print(f"BN calibration {n}/300")

    model.eval()
    conf = torch.zeros((20, 20), dtype=torch.long, device=device)
    for i in range(len(val)):
        scene = val[i]
        pred = student_forward(model, scene["xyz"], scene["rgb"], device).argmax(1)
        gt = torch.as_tensor(scene["labels"], device=device).long().reshape(-1)
        valid = torch.as_tensor(scene["valid_mask"], device=device).bool().reshape(-1)
        valid = valid & (gt >= 0) & (gt < 20)
        pairs = 20 * gt[valid] + pred[valid]
        conf += torch.bincount(pairs, minlength=400).reshape(20, 20)

hits = conf.diag().double()
union = conf.sum(0) + conf.sum(1) - hits
miou = 100 * (hits / union.clamp_min(1)).mean().item()
acc = 100 * (hits.sum() / conf.sum()).item()
lr = os.environ["START_LR"]
print(f"RESULT | T=4 | starting lr={lr} | epoch 59 | mIoU20={miou:.2f}% | Accuracy20={acc:.2f}%")

tmp = run_dir / "final_metrics.csv.tmp"
tmp.write_text("starting_lr,epoch,val_mIoU20_pct,val_accuracy20_pct\n"
               f"{lr},59,{miou:.6f},{acc:.6f}\n")
os.replace(tmp, run_dir / "final_metrics.csv")
PY
done
