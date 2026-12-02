"""
Filesystem layout for the project.

All paths resolve relative to the repository root by default. Set
THESIS_DATA_ROOT or THESIS_OUTPUT_ROOT to relocate inputs or outputs.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

def _root(env_var, default):
    value = os.environ.get(env_var)
    return Path(value).expanduser() if value else default

DATA_ROOT = _root('THESIS_DATA_ROOT', REPO_ROOT / 'data')
OUTPUT_ROOT = _root('THESIS_OUTPUT_ROOT', REPO_ROOT / 'outputs')

# Inputs: ScanNet
SCANNET_3D_DIR = DATA_ROOT / 'scannet_3d'                    # OpenScene preprocessed ScanNet
SCANNET_RAW_DIR = DATA_ROOT / 'scannet_raw'                  # ScanNet v2 scans
PLA_SCENES_DIR = DATA_ROOT / 'pla_scannet_pointgroup'        # PointGroup-format scenes for RegionPLC
MOSAIC3D_SCANNET_DIR = DATA_ROOT / 'mosaic3d_scannet'        # Pointcept-format scenes for Mosaic3D

# Inputs: Matterport3D
MOSAIC3D_MATTERPORT_DIR = DATA_ROOT / 'mosaic3d_matterport'  # Pointcept-format Matterport3D
MATTERPORT_3D_DIR = DATA_ROOT / 'matterport_3d'              # converted to OpenScene's format

# Teacher checkpoints
TEACHER_CKPT_DIR = DATA_ROOT / 'checkpoints'
MOSAIC3D_CKPT_PATH = TEACHER_CKPT_DIR / 'spunet34c.ckpt'
REGIONPLC_CKPT_PATH = TEACHER_CKPT_DIR / 'b15_707.pth'

# Outputs
PRECOMPUTED_ROOT = OUTPUT_ROOT / 'precomputed_logits'
RUNS_ROOT = OUTPUT_ROOT / 'runs'
WEIGHTS_DIR = OUTPUT_ROOT / 'weights'
CLASS_WEIGHTS_PATH = WEIGHTS_DIR / 'class_weights.pt'
TEACHER_WEIGHTS_PATH = WEIGHTS_DIR / 'teacher_class_weights.pt'