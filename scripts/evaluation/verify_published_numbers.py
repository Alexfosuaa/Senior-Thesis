"""
Check the teachers against their published numbers.

Common protocols for teacher-vs-student comparison: 20-class mIoU, and
19-class mIoU with otherfurniture ground truth ignored.

Reproduction checks, each under the paper's own protocol:
  RegionPLC (B15/N4 checkpoint): base / novel / hIoU vs. RegionPLC Table 2,
    with otherfurniture ignored.
  OpenScene, Mosaic3D: f-mIoU / f-mAcc. Mosaic3D's code (language_module.py)
    treats wall, floor and classes containing "other" as background: ignored in
    ground truth, unpredictable, and excluded from the 17-class mean (reading D).
    Readings A-C are kept for comparison. OpenScene calibrates the metric
    (57.5 / 72.4 in Mosaic3D Table 1).

Scores single-pass OpenScene (VERIFY_SOURCES), not the repeat5 targets the
student trains on; repeat5 is loaded separately for the f-mIoU check.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.datasets.scene_dataset import DistillationSceneDataset
from src.paths import PRECOMPUTED_ROOT, SCANNET_3D_DIR as OPENSCENE_RAW_ROOT

PLA_PREDS_ROOT = PRECOMPUTED_ROOT / 'pla_pg_preds'
OPENSCENE_REPEAT5_ROOT = PRECOMPUTED_ROOT / 'openscene_repeat5'

# (folder under PRECOMPUTED_ROOT, filename suffix, scale)
VERIFY_SOURCES = {
    'pla': ('pla_pg', '_vh_clean_2.pt', 1.0),
    'openscene': ('openscene', '_vh_clean_2.pt', 1.0),
    'mosaic3d': ('mosaic3d', '.pt', 1.0),
}

NUM_CLASSES = 20
CLASS_NAMES = [
    'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
    'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
    'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub', 'otherfurniture',
]
OTHERFURNITURE = 19
CLASSES_19 = [c for c in range(NUM_CLASSES) if c != OTHERFURNITURE]

# Readings A-C: background is wall and floor
BACKGROUND = [0, 1]
FOREGROUND = [c for c in range(NUM_CLASSES) if c not in BACKGROUND]
FG_INDEX = torch.tensor(FOREGROUND)

# Reading D (Mosaic3D's code): background is wall, floor and otherfurniture
MOSAIC_BACKGROUND = [0, 1, OTHERFURNITURE]
MOSAIC_FOREGROUND = [c for c in range(NUM_CLASSES) if c not in MOSAIC_BACKGROUND]
MOSAIC_FG_INDEX = torch.tensor(MOSAIC_FOREGROUND)

TEACHER_NAMES = list(DistillationSceneDataset.TEACHER_NAMES)
FMIOU_MODELS = ['openscene', 'openscene_repeat5', 'mosaic3d']
FMIOU_PUBLISHED = {
    'openscene': 'OpenScene-3D official ckpt: 57.5 / 72.4',
    'openscene_repeat5': 'OpenScene-3D official ckpt: 57.5 / 72.4',
    'mosaic3d': 'Mosaic3D ScanNet-only: 65.0 / 82.5   all 5 datasets: 68.1 / 84.4',
}

B15_N4 = {
    'base': [0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 17, 18],
    # sofa, bookshelf, desk, toilet
    'novel': [5, 9, 12, 16],
    'published': {'base': 68.2, 'novel': 70.7, 'hIoU': 69.4},
}

def load_pla_preds(scene_id):
    '''
    RegionPLC's calibrated per-point predictions for one scene.
    '''
    return torch.load(PLA_PREDS_ROOT / 'val' / f'{scene_id}_vh_clean_2.pt', map_location='cpu')

def load_openscene_repeat5(scene_id):
    '''
    OpenScene logits summed over 5 test-time-augmented passes.
    '''
    return torch.load(OPENSCENE_REPEAT5_ROOT / 'val' / f'{scene_id}_vh_clean_2.pt', map_location='cpu')

def confusion(gt, pred):
    '''
    Rows are ground truth, columns are predictions.
    '''
    counts = torch.bincount(gt * NUM_CLASSES + pred, minlength=NUM_CLASSES * NUM_CLASSES)
    return counts.reshape(NUM_CLASSES, NUM_CLASSES)

def empty_confusions(names):
    return {n: torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64) for n in names}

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
    '''
    Mean IoU and mean per-class recall over the given classes, in percent.
    '''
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
    '''
    Remove these classes' ground-truth points from evaluation.
    '''
    conf = conf.clone()
    conf[classes, :] = 0
    return conf

def harmonic_mean(a, b):
    return 2 * a * b / (a + b) if (a + b) > 0 else 0.0

def print_split_check(title, ious, split):
    base_iou = sum(ious[c] for c in split['base']) / len(split['base'])
    novel_iou = sum(ious[c] for c in split['novel']) / len(split['novel'])
    pub = split['published']
    print(f'\n{title}:')
    print(f'  ours:      mIoU^B={base_iou * 100:.1f}  mIoU^N={novel_iou * 100:.1f}  '
          f'hIoU={harmonic_mean(base_iou, novel_iou) * 100:.1f}')
    print(f'  published: mIoU^B={pub["base"]:.1f}  mIoU^N={pub["novel"]:.1f}  hIoU={pub["hIoU"]:.1f}')
    for c in split['novel']:
        print(f'    novel {CLASS_NAMES[c]:<16}{ious[c] * 100:.1f}')

def build_confusions(val_dataset):
    '''
    One pass over val, accumulating every confusion matrix the checks need.
    '''
    confusions = empty_confusions(TEACHER_NAMES)
    # argmax over 20, 18 (no wall/floor) and 17 (no wall/floor/otherfurniture) classes
    fm_conf_all = empty_confusions(FMIOU_MODELS)
    fm_conf_fg_only = empty_confusions(FMIOU_MODELS)
    fm_conf_mosaic = empty_confusions(FMIOU_MODELS)

    for idx in range(len(val_dataset)):
        sample = val_dataset[idx]
        mask = sample['valid_mask']
        gt = sample['labels'][mask]

        for t, name in enumerate(TEACHER_NAMES):
            if name == 'pla':
                # Calibrated prediction, not the argmax of RegionPLC's raw scores
                preds = load_pla_preds(sample['scene_id'])[mask]
            else:
                preds = sample['teacher_logits'][t].argmax(dim=1)[mask]
            confusions[name] += confusion(gt, preds)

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
    return confusions, fm_conf_all, fm_conf_fg_only, fm_conf_mosaic

def main():
    val_dataset = DistillationSceneDataset('val', OPENSCENE_RAW_ROOT, PRECOMPUTED_ROOT,
                                           teacher_sources=VERIFY_SOURCES)
    print(f'[data] val scenes: {len(val_dataset)}')
    confusions, fm_conf_all, fm_conf_fg_only, fm_conf_mosaic = build_confusions(val_dataset)

    # 1. Common protocols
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

    # 2. RegionPLC B15/N4 vs. RegionPLC Table 2
    pla_ious = iou_per_class(confusions['pla'])
    pla_ious_19 = iou_per_class(drop_gt_rows(confusions['pla'], [OTHERFURNITURE]))
    print('\n--- RegionPLC (B15/N4 checkpoint) ---')
    print_split_check('B15/N4, otherfurniture counted (20-class)', pla_ious, B15_N4)
    print_split_check('B15/N4, otherfurniture ignored (their protocol)', pla_ious_19, B15_N4)

    # 3. Mosaic3D-style f-mIoU / f-mAcc
    print('\n--- f-mIoU / f-mAcc under four readings of "excluding background classes" ---')
    print('  A: average over 18 classes (no wall/floor)')
    print('  B: A + wall/floor ground-truth points ignored')
    print('  C: B + model may only predict those 18 classes')
    print("  D: Mosaic3D's code: wall/floor/otherfurniture ignored and unpredictable, average over 17")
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

if __name__ == '__main__':
    main()