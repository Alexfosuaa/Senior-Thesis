"""
Trains the student using the three teachers' saved logits, plus ground-truth labels.

Teacher targets come from DistillationSceneDataset's defaults: RegionPLC calibrated
(pla_pg_calib), OpenScene repeat5 / 5, and Mosaic3D. They are standardized per point
and averaged with equal weights (distillation_loss.combine_teacher_targets).
"""

import os, sys
import random
import torch

REPO_ROOT = os.getcwd()
sys.path.insert(0, REPO_ROOT)

from src.student.student_mink_unet import SimpleStudentUNet
from src.student.student_forward import student_forward
from src.datasets.augmentation import augment_point_cloud
from src.losses.distillation_loss import distillation_loss
from src.datasets.scene_dataset import DistillationSceneDataset

OPENSCENE_RAW_ROOT = os.path.expanduser('~/project_cpsc4900/cpsc4900_afo6/openscene/scannet_3d')
PRECOMPUTED_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/precomputed_logits')
CHECKPOINT_DIR = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/student_checkpoints_v2')
CLASS_WEIGHTS_PATH = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/student_checkpoints/class_weights.pt')

NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
ALPHA = 0.5
TEMPERATURE = 0.25   # lowest NLL of the combined teacher target on train points (was 4.0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[setup] device: {device}')

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

train_dataset = DistillationSceneDataset('train', OPENSCENE_RAW_ROOT, PRECOMPUTED_ROOT)
val_dataset = DistillationSceneDataset('val', OPENSCENE_RAW_ROOT, PRECOMPUTED_ROOT)
print(f'[data] train scenes: {len(train_dataset)}, val scenes: {len(val_dataset)}')
print(f'[data] teacher sources: {train_dataset.teacher_sources}')

model = SimpleStudentUNet(in_channels=3, D=3).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

latest_ckpt_path = os.path.join(CHECKPOINT_DIR, 'latest.pt')
best_ckpt_path = os.path.join(CHECKPOINT_DIR, 'best.pt')

class_weights = torch.load(CLASS_WEIGHTS_PATH, map_location=device)

# Pick up from the last checkpoint if one exists, in case the job got cut off partway through.
start_epoch = 0
best_val_loss = float('inf')
if os.path.exists(latest_ckpt_path):
    checkpoint = torch.load(latest_ckpt_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint.get('best_val_loss', float('inf'))
    print(f'[checkpoint] resuming from epoch {start_epoch}, best val loss so far: {best_val_loss:.4f}')


def run_one_scene(sample, train):
    xyz = sample['xyz']
    rgb = sample['rgb']
    if train:
        # Random rotation, scale and jitter. Point order doesn't change, so the
        # teachers' per-point targets still line up.
        xyz, rgb = augment_point_cloud(xyz, rgb)

    labels = sample['labels'].to(device)
    valid_mask = sample['valid_mask'].to(device)
    teacher_logits = [t.to(device) for t in sample['teacher_logits']]

    student_logits = student_forward(model, xyz, rgb, device)

    loss = distillation_loss(
        student_logits, teacher_logits, labels, valid_mask,
        temperature=TEMPERATURE, alpha=ALPHA, class_weights=class_weights)

    if train:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return loss.item()


def train_one_epoch(epoch):
    model.train()
    indices = list(range(len(train_dataset)))
    random.shuffle(indices)

    total_loss = 0.0
    for i, idx in enumerate(indices):
        sample = train_dataset[idx]
        total_loss += run_one_scene(sample, train=True)

        if (i + 1) % 100 == 0:
            print(f'  epoch {epoch}: {i + 1}/{len(indices)} scenes, avg loss so far {total_loss / (i + 1):.4f}')

    return total_loss / len(indices)


def validate(epoch):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for idx in range(len(val_dataset)):
            sample = val_dataset[idx]
            total_loss += run_one_scene(sample, train=False)

    return total_loss / len(val_dataset)


for epoch in range(start_epoch, NUM_EPOCHS):
    train_loss = train_one_epoch(epoch)
    val_loss = validate(epoch)
    print(f'[epoch {epoch}] train loss: {train_loss:.4f}, val loss: {val_loss:.4f}')

    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'best_val_loss': best_val_loss,
    }, latest_ckpt_path)
    print(f'[checkpoint] saved at epoch {epoch}')

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
        }, best_ckpt_path)
        print(f'[checkpoint] new best (val loss {val_loss:.4f})')

print('\nTRAINING DONE')