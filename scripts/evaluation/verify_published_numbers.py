"""
Checks our teachers' outputs against the numbers their papers report, using
each paper's own protocol where that isn't a plain all-20-class mIoU.

Common protocols (for comparing teachers with the student):
  20-class mIoU, and 19-class mIoU with otherfurniture ground-truth points ignored.

Per-paper reproduction checks:
- PLA teacher: the checkpoint (b15_707.pth) is RegionPLC's B15/N4 model, so it's
  compared with RegionPLC Table 2, scored their way (otherfurniture ignored).
- OpenScene / Mosaic3D: Mosaic3D reports f-mIoU / f-mAcc. Its code
  (DenseLanguageLitModule, language_module.py) treats wall, floor and any class
  containing "other" as background: those ground-truth points are ignored, those
  classes can't be predicted, and mIoU/mAcc average over the other 17 classes.
  That's reading D below. A-C are kept for comparison. Calibrated on OpenScene,
  which Mosaic3D's Table 1 lists at 57.5 / 72.4.

Uses single-pass OpenScene (VERIFY_SOURCES), not the repeat5 version the student
trains on, so the reproduction numbers stay comparable. repeat5 is loaded
separately for section 3.
"""

import os, sys
import torch

REPO_ROOT = os.getcwd()
sys.path.insert(0, REPO_ROOT)

from src.datasets.scene_dataset import DistillationSceneDataset

OPENSCENE_RAW_ROOT = os.path.expanduser('~/project_cpsc4900/cpsc4900_afo6/openscene/scannet_3d')
PRECOMPUTED_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/precomputed_logits')
PLA_PREDS_ROOT = os.path.join(PRECOMPUTED_ROOT, 'pla_pg_preds')
OPENSCENE_REPEAT5_ROOT = os.path.join(PRECOMPUTED_ROOT, 'openscene_repeat5')

# Teacher versions this script scores: (folder under PRECOMPUTED_ROOT, filename suffix, scale)
VERIFY_SOURCES = {
    'pla':       ('pla_pg', '_vh_clean_2.pt', 1.0),
    'openscene': ('openscene', '_vh_clean_2.pt', 1.0),
    'mosaic3d':  ('mosaic3d', '.pt', 1.0),
}

NUM_CLASSES = 20
CLASS_NAMES = [
    'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
    'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
    'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub', 'otherfurniture',
]
OTHERFURNITURE = 19
CLASSES_19 = [c for c in range(NUM_CLASSES) if c != OTHERFURNITURE]

# Readings A-C: background = wall, floor
BACKGROUND = [0, 1]
FOREGROUND = [c for c in range(NUM_CLASSES) if c not in BACKGROUND]
FG_INDEX = torch.tensor(FOREGROUND)

# Reading D (Mosaic3D's code): background = wall, floor, otherfurniture
MOSAIC_BACKGROUND = [0, 1, OTHERFURNITURE]
MOSAIC_FOREGROUND = [c for c in range(NUM_CLASSES) if c not in MOSAIC_BACKGROUND]
MOSAIC_FG_INDEX = torch.tensor(MOSAIC_FOREGROUND)

TEACHER_NAMES = ['pla', 'openscene', 'mosaic3d']   # order of sample['teacher_logits']
FMIOU_MODELS = ['openscene', 'openscene_repeat5', 'mosaic3d']
FMIOU_PUBLISHED = {
    'openscene': 'OpenScene-3D official ckpt: 57.5 / 72.4',
    'openscene_repeat5': 'OpenScene-3D official ckpt: 57.5 / 72.4',
    'mosaic3d': 'Mosaic3D ScanNet-only: 65.0 / 82.5   all 5 datasets: 68.1 / 84.4',
}

val_dataset = DistillationSceneDataset('val', OPENSCENE_RAW_ROOT, PRECOMPUTED_ROOT,
                                       teacher_sources=VERIFY_SOURCES)
print(f'[data] val scenes: {len(val_dataset)}')


def load_pla_preds(scene_id):
    """PLA's own corrected per-point class predictions for one scene."""
    path = os.path.join(PLA_PREDS_ROOT, 'val', scene_id + '_vh_clean_2.pt')
    return torch.load(path, map_location='cpu')


def load_openscene_repeat5(scene_id):
    """OpenScene logits summed over 5 test-time-augmented passes."""
    path = os.path.join(OPENSCENE_REPEAT5_ROOT, 'val', scene_id + '_vh_clean_2.pt')
    return torch.load(path, map_location='cpu')


def confusion(gt, pred):
    """Rows are true classes, columns are predictions."""
    counts = torch.bincount(gt * NUM_CLASSES + pred, minlength=NUM_CLASSES * NUM_CLASSES)
    return counts.reshape(NUM_CLASSES, NUM_CLASSES)


def empty_confusions(names):
    return {n: torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64) for n in names}


# One pass over val, building every confusion matrix we need.
confusions = empty_confusions(TEACHER_NAMES)
fm_conf_all = empty_confusions(FMIOU_MODELS)          # argmax over all 20 classes
fm_conf_fg_only = empty_confusions(FMIOU_MODELS)      # argmax over 18 classes (no wall/floor)
fm_conf_mosaic = empty_confusions(FMIOU_MODELS)       # argmax over 17 classes (no wall/floor/otherfurniture)

for idx in range(len(val_dataset)):
    sample = val_dataset[idx]
    mask = sample['valid_mask']
    gt = sample['labels'][mask]

    # 20-class predictions for every teacher
    for t, name in enumerate(TEACHER_NAMES):
        if name == 'pla':
            # PLA's corrected prediction, not a naive argmax of its raw scores
            preds = load_pla_preds(sample['scene_id'])[mask]
        else:
            preds = sample['teacher_logits'][t].argmax(dim=1)[mask]
        confusions[name] += confusion(gt, preds)

    # f-mIoU readings need the logits, to restrict which classes can be predicted
    fm_logits = {
        'openscene': sample['teacher_logits'][TEACHER_NAMES.index('openscene')][mask],
        'openscene_repeat5': load_openscene_repeat5(sample['scene_id'])[mask],
        'mosaic3d': sample['teacher_logits'][TEACHER_NAMES.index('mosaic3d')][mask],
    }
    for name in FMIOU_MODELS:
        lg = fm_logits[name].float()
        fm_conf_all[name] += confusion(gt, lg.argmax(dim=1))
        fm_conf_fg_only[name] += confusion(gt, FG_INDEX[lg[:, FOREGROUND].argmax(dim=1)])
        fm_conf_mosaic[name] += confusion(gt, MOSAIC_FG_INDEX[lg[:, MOSAIC_FOREGROUND].argmax(dim=1)])

    if (idx + 1) % 50 == 0:
        print(f'  {idx + 1}/{len(val_dataset)} scenes done')


# Metric helpers

def iou_per_class(conf):
    ious = []
    for c in range(NUM_CLASSES):
        tp = conf[c, c].item()
        fp = conf[:, c].sum().item() - tp
        fn = conf[c, :].sum().item() - tp
        denom = tp + fp + fn
        ious.append(tp / denom if denom > 0 else float('nan'))
    return ious


def miou_macc(conf, classes):
    """Mean IoU and mean accuracy (per-class recall) over the given classes, in %."""
    ious, accs = [], []
    for c in classes:
        tp = conf[c, c].item()
        row = conf[c, :].sum().item()
        col = conf[:, c].sum().item()
        union = row + col - tp
        ious.append(tp / union if union > 0 else float('nan'))
        accs.append(tp / row if row > 0 else float('nan'))
    return 100 * sum(ious) / len(ious), 100 * sum(accs) / len(accs)


def drop_gt_rows(conf, classes):
    """Remove these classes' ground-truth points from evaluation entirely."""
    conf = conf.clone()
    conf[classes, :] = 0
    return conf


def harmonic_mean(a, b):
    return 2 * a * b / (a + b) if (a + b) > 0 else 0.0


# 1. Common protocols, all teachers: 20-class, and 19-class with otherfurniture ignored

print('\n--- results (common protocols) ---')
for name in TEACHER_NAMES:
    ious = iou_per_class(confusions[name])
    ious_19 = iou_per_class(drop_gt_rows(confusions[name], [OTHERFURNITURE]))
    miou_20 = sum(ious) / len(ious)
    miou_19 = sum(ious_19[c] for c in CLASSES_19) / len(CLASSES_19)

    print(f'\n{name}:')
    print(f'  20-class mIoU:                           {miou_20:.4f}')
    print(f'  19-class mIoU (otherfurniture ignored):  {miou_19:.4f}')
    print(f'  {"class":<16}{"20-class":>10}{"19-class":>10}')
    for c, class_name in enumerate(CLASS_NAMES):
        iou_19 = f'{ious_19[c]:.4f}' if c != OTHERFURNITURE else '-'
        print(f'  {class_name:<16}{ious[c]:>10.4f}{iou_19:>10}')


# 2. PLA teacher (RegionPLC B15/N4) vs RegionPLC Table 2

B15_N4 = {
    'base':  [0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 17, 18],
    'novel': [5, 9, 12, 16],   # sofa, bookshelf, desk, toilet
    'published': {'base': 68.2, 'novel': 70.7, 'hIoU': 69.4},
}


def print_split_check(title, ious, split):
    base_iou = sum(ious[c] for c in split['base']) / len(split['base'])
    novel_iou = sum(ious[c] for c in split['novel']) / len(split['novel'])
    pub = split['published']
    print(f'\n{title}:')
    print(f'  ours:      mIoU^B={base_iou * 100:.1f}  mIoU^N={novel_iou * 100:.1f}  hIoU={harmonic_mean(base_iou, novel_iou) * 100:.1f}')
    print(f'  published: mIoU^B={pub["base"]:.1f}  mIoU^N={pub["novel"]:.1f}  hIoU={pub["hIoU"]:.1f}')
    for c in split['novel']:
        print(f'    novel {CLASS_NAMES[c]:<16}{ious[c] * 100:.1f}')


pla_ious = iou_per_class(confusions['pla'])
pla_ious_19 = iou_per_class(drop_gt_rows(confusions['pla'], [OTHERFURNITURE]))

print('\n--- PLA teacher (RegionPLC B15/N4 checkpoint) ---')
print_split_check('B15/N4, otherfurniture counted (20-class)', pla_ious, B15_N4)
print_split_check('B15/N4, otherfurniture ignored (their protocol)', pla_ious_19, B15_N4)


# 3. Mosaic3D-style f-mIoU / f-mAcc, calibrated on OpenScene

print('\n--- f-mIoU / f-mAcc under four readings of "excluding background classes" ---')
print('  A: average over 18 classes (no wall/floor)')
print('  B: A + wall/floor ground-truth points ignored')
print('  C: B + model may only predict those 18 classes')
print('  D: Mosaic3D\'s code: wall/floor/otherfurniture ignored and unpredictable, average over 17')
for name in FMIOU_MODELS:
    plain, _ = miou_macc(fm_conf_all[name], range(NUM_CLASSES))
    a = miou_macc(fm_conf_all[name], FOREGROUND)
    b = miou_macc(drop_gt_rows(fm_conf_all[name], BACKGROUND), FOREGROUND)
    c = miou_macc(drop_gt_rows(fm_conf_fg_only[name], BACKGROUND), FOREGROUND)
    d = miou_macc(drop_gt_rows(fm_conf_mosaic[name], MOSAIC_BACKGROUND), MOSAIC_FOREGROUND)
    print(f'\n{name}   (plain 20-class mIoU {plain:.1f})')
    print(f'  A  {a[0]:5.1f} / {a[1]:5.1f}')
    print(f'  B  {b[0]:5.1f} / {b[1]:5.1f}')
    print(f'  C  {c[0]:5.1f} / {c[1]:5.1f}')
    print(f'  D  {d[0]:5.1f} / {d[1]:5.1f}')
    print(f'  published: {FMIOU_PUBLISHED[name]}')