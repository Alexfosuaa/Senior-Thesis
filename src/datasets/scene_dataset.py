import os
import numpy as np
import torch
from torch.utils.data import Dataset

IGNORE_LABEL = 255


class DistillationSceneDataset(Dataset):
    '''
    Loads one ScanNet scene with its point cloud, ground-truth labels, and all
    three teachers' saved logits. These all line up point-by-point.

    Arg(s):
        split : str
            'train' or 'val'
        openscene_raw_root : str
            folder with the raw scene files (xyz, rgb, labels)
        precomputed_root : str
            folder with the saved teacher logits
        teacher_sources : dict or None
            per teacher, (folder under precomputed_root, filename suffix, scale).
            None uses DEFAULT_TEACHER_SOURCES.
    '''

    TEACHER_NAMES = ('pla', 'openscene', 'mosaic3d')

    # The versions the student learns from.
    DEFAULT_TEACHER_SOURCES = {
        'pla':       ('pla_pg_calib', '_vh_clean_2.pt', 1.0),             # RegionPLC on centered (PointGroup) data, calibrated (log-probabilities)
        'openscene': ('openscene_repeat5', '_vh_clean_2.pt', 0.2),  # sum of 5 passes, x0.2 = average
        'mosaic3d':  ('mosaic3d', '.pt', 1.0),
    }

    def __init__(self, split, openscene_raw_root, precomputed_root, teacher_sources=None):
        assert split in ('train', 'val')

        self.split = split
        self.openscene_raw_root = openscene_raw_root
        self.precomputed_root = precomputed_root
        self.teacher_sources = teacher_sources or self.DEFAULT_TEACHER_SOURCES

        # Get the scene list from OpenScene's folder; all three teachers have the same scenes.
        folder, suffix, _ = self.teacher_sources['openscene']
        openscene_dir = os.path.join(precomputed_root, folder, split)
        self.scene_ids = sorted(
            fname[:-len(suffix)]
            for fname in os.listdir(openscene_dir)
            if fname.endswith(suffix)
        )

    def __len__(self):
        return len(self.scene_ids)

    def _load_teacher(self, teacher_name, scene_id):
        folder, suffix, scale = self.teacher_sources[teacher_name]
        path = os.path.join(self.precomputed_root, folder, self.split, scene_id + suffix)
        logits = torch.load(path, map_location='cpu').float()
        return logits * scale if scale != 1.0 else logits

    def __getitem__(self, idx):
        scene_id = self.scene_ids[idx]

        # Load the point cloud and ground-truth labels.
        scene_pth = os.path.join(
            self.openscene_raw_root, self.split, scene_id + '_vh_clean_2.pth')
        xyz, rgb, labels = torch.load(scene_pth, map_location='cpu')

        xyz = torch.as_tensor(np.asarray(xyz, dtype=np.float32))
        rgb = torch.as_tensor(np.asarray(rgb, dtype=np.float32))
        labels = torch.as_tensor(np.asarray(labels, dtype=np.int64))

        valid_mask = labels != IGNORE_LABEL

        # Load each teacher's saved logits for this scene.
        teacher_logits = [self._load_teacher(name, scene_id) for name in self.TEACHER_NAMES]

        return {
            'scene_id': scene_id,
            'xyz': xyz,
            'rgb': rgb,
            'labels': labels,
            'valid_mask': valid_mask,
            'teacher_logits': teacher_logits,
        }