from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Ignore label in OpenScene's preprocessed ScanNet
IGNORE_LABEL = 255

class DistillationSceneDataset(Dataset):
    '''
    One ScanNet scene with its points, ground-truth labels, and the three
    teachers' saved logits, all in the same point order.

    Arg(s):
        split : str
            'train' or 'val'
        scannet_root : str or Path
            OpenScene's preprocessed ScanNet (xyz, rgb, labels)
        precomputed_root : str or Path
            saved teacher logits
        teacher_sources : dict or None
            teacher name -> (folder under precomputed_root, filename suffix, scale);
            None uses DEFAULT_TEACHER_SOURCES
    '''

    # Order must match the rows of teacher_class_weights.pt.
    # 'pla' is the RegionPLC checkpoint, run through the PLA codebase.
    TEACHER_NAMES = ('pla', 'openscene', 'mosaic3d')

    DEFAULT_TEACHER_SOURCES = {
        # calibrated log-probabilities on centered (PointGroup) data
        'pla': ('pla_pg_calib', '_vh_clean_2.pt', 1.0),
        # sum of 5 test-time passes; 0.2 gives the average
        'openscene': ('openscene_repeat5', '_vh_clean_2.pt', 0.2),
        'mosaic3d': ('mosaic3d', '.pt', 1.0),
    }

    def __init__(self, split, scannet_root, precomputed_root, teacher_sources=None):
        if split not in ('train', 'val'):
            raise ValueError(f'unknown split: {split}')
        self.split = split
        self.scannet_root = Path(scannet_root)
        self.precomputed_root = Path(precomputed_root)
        self.teacher_sources = teacher_sources or self.DEFAULT_TEACHER_SOURCES

        # All teachers cover the same scenes; take the list from OpenScene's folder.
        folder, suffix, _ = self.teacher_sources['openscene']
        self.scene_ids = sorted(
            p.name[:-len(suffix)]
            for p in (self.precomputed_root / folder / split).iterdir()
            if p.name.endswith(suffix))

    def __len__(self):
        return len(self.scene_ids)

    def _load_teacher(self, name, scene_id):
        folder, suffix, scale = self.teacher_sources[name]
        path = self.precomputed_root / folder / self.split / f'{scene_id}{suffix}'
        return torch.load(path, map_location='cpu').float() * scale

    def __getitem__(self, idx):
        scene_id = self.scene_ids[idx]
        xyz, rgb, labels = torch.load(
            self.scannet_root / self.split / f'{scene_id}_vh_clean_2.pth', map_location='cpu')
        labels = torch.as_tensor(np.asarray(labels, dtype=np.int64))
        return {
            'scene_id': scene_id,
            'xyz': torch.as_tensor(np.asarray(xyz, dtype=np.float32)),
            'rgb': torch.as_tensor(np.asarray(rgb, dtype=np.float32)),
            'labels': labels,
            'valid_mask': labels != IGNORE_LABEL,
            'teacher_logits': [self._load_teacher(n, scene_id) for n in self.TEACHER_NAMES],
        }