# Distilling Open-Vocabulary 3D Teachers into a Compact Point Cloud Segmentation Model

CS Senior Thesis, Yale University (CPSC 4900, Fall 2026)
Author: Alexandra Owusu
Advisor: Alex Wong

## Overview

A 6.2M-parameter sparse-convolutional student is trained for ScanNet v2
semantic segmentation from ground-truth labels and the combined per-point
predictions of three open-vocabulary 3D teachers:

- [OpenScene](https://github.com/pengsongyou/openscene) (3D distilled model)
- [RegionPLC](https://arxiv.org/abs/2304.00962) (B15/N4 checkpoint, run through the [PLA](https://github.com/CVMI-Lab/PLA) codebase)
- [Mosaic3D](https://github.com/NVlabs/Mosaic3D) (spunet34c)

Teacher outputs are standardized per point, weighted per class by each
teacher's training-set IoU, and distilled with a KL term alongside
class-weighted cross-entropy. Each teacher was first reproduced against its
published numbers. Generalization is tested on Matterport3D without
retraining.

## Results

### ScanNet v2

ScanNet v2 validation (312 scenes), 20-class mIoU. Students are evaluated at
the final epoch after BatchNorm recalibration on 300 fixed training scenes.
Student rows are the mean of seeds 0 and 1, with the individual seeds in
parentheses.

| Model | Params | mIoU | Accuracy |
|---|---|---|---|
| RegionPLC (B15/N4) | ~11M | 59.89 | 85.49 |
| Mosaic3D (spunet34c) | ~34M | 46.54 | 75.01 |
| OpenScene 3D (5 passes) | 15.6M | 46.13 | 69.77 |
| Student, agreement-gated KD, T = 4 | 6.2M | 44.93 (45.14, 44.72) | 77.03 |
| Student, agreement-gated KD, T = 0.25 | 6.2M | 43.53 (42.58, 44.48) | 77.57 |
| Student, labels only | 6.2M | 41.80 (42.02, 41.58) | 75.77 |

Teacher parameter counts other than OpenScene's are approximate. The same
configuration varies by up to about 2 mIoU points between seeds, so smaller
single-seed differences in the logs should be read as inconclusive.

### Matterport3D (no retraining)

Matterport3D test set (406 regions), without retraining. The students and
OpenScene are trained on ScanNet; the Mosaic3D checkpoint on ScanNet,
ARKitScenes and ScanNet++. None has seen Matterport3D. Ceiling has no ScanNet
class and is ignored; Matterport3D's "other" is scored as otherfurniture.
Students use the same protocol as above, keeping their ScanNet BatchNorm
statistics. RegionPLC was not evaluated on Matterport3D.

| Model | mIoU | Accuracy |
|---|---|---|
| Mosaic3D (spunet34c) | 34.06 | 62.54 |
| OpenScene 3D (5 passes) | 33.19 | 62.43 |
| Student, agreement-gated KD, T = 4 | 28.67 (28.34, 29.00) | 67.59 |
| Student, agreement-gated KD, T = 0.25 | 27.35 (27.35, 27.35) | 68.00 |
| Student, labels only | 26.30 (27.06, 25.54) | 66.81 |

Prompted with all 21 Matterport3D classes (ceiling included), the teachers
score 34.39 (OpenScene) and 34.17 (Mosaic3D) mIoU; the 20-class student
cannot predict ceiling. OpenScene's 34.39 matches the 34.4 reported for the
same released weights by [GeoGuide](https://arxiv.org/abs/2603.26260)
(Tao et al., CVPR 2026, Table 3).

## Repository structure

    src/
      paths.py                   all filesystem paths
      segmentation/              wrappers around each teacher codebase
      student/                   student networks and the voxelized forward pass
      losses/                    distillation loss
      datasets/                  scene loader and augmentation
    scripts/
      data/                      RegionPLC preprocessing, Matterport3D conversion
      teachers/                  precompute teacher logits
      training/                  train students (ablations/: launchers as run)
      evaluation/                evaluation and teacher reproduction checks
    tests/                       manual checks on real scenes (GPU and data required)
    results/                     logs and evaluation output behind the thesis numbers
    envs/                        conda environment files
    external_src/segmentation/   teacher codebases (git submodules)

The `external_src/segmentation/*` folders are git submodules pinned to the
exact commit of each original codebase. Each wrapper in `src/segmentation/`
loads its submodule and exposes the same interface (`forward()`).

All three teachers use the 20-class ScanNet label set in the same order, so
their per-class logits line up without remapping. In code and folder names,
`pla` refers to the RegionPLC checkpoint.

## Setup

    git clone --recurse-submodules https://github.com/Alexfosuaa/Senior-Thesis

If already cloned without submodules: `git submodule update --init --recursive`.

The code was run on Yale's Bouchet cluster (A40 GPUs). Each teacher has its
own conda environment, kept under `ycrc_conda/envs/` outside version control;
`envs/*.yml` lists each one. Student training and evaluation use `openscene`.

| Environment | Used for | PyTorch | Sparse convolution |
|---|---|---|---|
| `openscene` | OpenScene teacher, student training and evaluation | 1.7.1 (CUDA 11.0) | MinkowskiEngine 0.5.4 |
| `pla` | RegionPLC teacher | 1.8.1 (CUDA 11.1) | spconv 2.1.25 |
| `mosaic3d` | Mosaic3D teacher | 2.2.2 (CUDA 12.1) | spconv 2.3.6 |

    module load miniconda
    conda activate openscene   # or: pla, mosaic3d for those teachers' scripts

The CUDA builds of PyTorch, MinkowskiEngine and spconv may need to be
installed separately, following each teacher's own instructions.

## Data and checkpoints

Paths are defined in `src/paths.py` and resolve inside the repository by
default. Set `THESIS_DATA_ROOT` or `THESIS_OUTPUT_ROOT` to keep data or
outputs elsewhere.

    data/
      scannet_3d/               OpenScene's preprocessed ScanNet (scripts/download_dataset.sh in OpenScene)
      scannet_raw/              official ScanNet v2 scans
      pla_scannet_pointgroup/   RegionPLC inputs, from scripts/data/preprocess_pla_scannet.py
      mosaic3d_scannet/         Mosaic3D inputs
      mosaic3d_matterport/      Pointcept's preprocessed Matterport3D (train/val/test)
      matterport_3d/            Matterport3D test regions in OpenScene's format
      checkpoints/              b15_707.pth (RegionPLC), spunet34c.ckpt (Mosaic3D)
    outputs/
      precomputed_logits/       teacher outputs, one file per scene
      runs/                     student checkpoints and training/evaluation logs, one directory per run
      weights/                  class weights and per-class teacher weights

ScanNet access requires agreeing to the official
[Terms of Use](http://kaldir.vc.cit.tum.de/scannet/ScanNet_TOS.pdf).
Each teacher expects its own format:

- **OpenScene**: the preprocessed release from OpenScene's
  `scripts/download_dataset.sh` (`scannet_3d/{train,val}`: coords, colors,
  labels). This copy also provides the ground truth for every evaluation.
- **RegionPLC**: PLA's preprocessed data is behind a dead link
  ([CVMI-Lab/PLA#63](https://github.com/CVMI-Lab/PLA/issues/63)), so the
  scenes are rebuilt from raw ScanNet with a port of PointGroup's
  preprocessing (`scripts/data/preprocess_pla_scannet.py`). Its output matches
  OpenScene's points and labels on every scene. The checkpoint is
  `b15_707.pth` from [jihanyang/RegionPLC](https://huggingface.co/jihanyang/RegionPLC).
- **Mosaic3D**: geometry and labels from
  [Pointcept/scannet-compressed](https://huggingface.co/datasets/Pointcept/scannet-compressed),
  with annotations from [junhalee/Mosaic3D](https://huggingface.co/datasets/junhalee/Mosaic3D).
  The checkpoint is `spunet34c.ckpt`, linked from the Mosaic3D README.

The OpenScene checkpoint (`scannet_openseg.pth.tar`) is downloaded
automatically on first use.

**Matterport3D** comes from Pointcept's preprocessed copy,
[Pointcept/matterport3d-compressed](https://huggingface.co/datasets/Pointcept/matterport3d-compressed)
(gated; access must be requested). OpenScene's own preprocessed release was
unavailable. Mosaic3D reads it directly; `scripts/data/convert_matterport_pointcept.py`
converts the test regions to OpenScene's format for OpenScene and the student.

## Reproducing the results

1. Teacher logits (each in its teacher's environment):

       python scripts/teachers/precompute_openscene_logits.py --repeats 1
       python scripts/teachers/precompute_openscene_logits.py --repeats 5
       python scripts/data/preprocess_pla_scannet.py
       python scripts/teachers/precompute_pla_logits.py
       python scripts/teachers/precompute_mosaic3d_logits.py

2. Teacher reproduction against the published numbers:

       python scripts/evaluation/verify_published_numbers.py

3. Class weights: `python scripts/training/compute_class_weights.py`.
   The per-class teacher weights (`outputs/weights/teacher_class_weights.pt`)
   are included in the repository.

4. Train a student. Agreement-gated distillation with per-class teacher
   weights:

       python -u scripts/training/train_minkunet_student.py --run_name student_kd_agreement_e60 \
           --teacher_weights outputs/weights/teacher_class_weights.pt --agreement_gated_kd

   The best configuration adds `--temperature 4`. Other runs differ only in
   flags:

   | Run | Flags |
   |---|---|
   | labels only | `--alpha 1.0` |
   | teachers only | `--alpha 0` |
   | equal teacher weighting | omit `--teacher_weights` |
   | T = 4 | `--temperature 4` |
   | Hinton-style KD | `--temperature 4 --hinton_kd` |
   | wider student | `--width_mult 1.125` |
   | learning rate | `--lr 5e-4` |
   | 20 / 30 epochs | `--epochs 20` / `--epochs 30` |
   | second seed | `--seed 1` |

   Alternative architectures:

       python -u scripts/training/train_alt_students.py --arch resunet --width 22 \
           --run_name full_resunet_w22_s0_e60 --agreement_gated_kd \
           --teacher_weights outputs/weights/teacher_class_weights.pt

5. Evaluate:

       python scripts/evaluation/evaluate_all.py --runs student_kd_agreement_e60
       python scripts/evaluation/eval_alt_students.py --run_name full_resunet_w22_s0_e60
       python scripts/evaluation/score_train_val.py --run_name <run> --checkpoints 'epoch_*.pt'

6. Matterport3D. `--classes matterport21` prompts the teachers with all 21
   classes:

       python scripts/data/convert_matterport_pointcept.py
       python scripts/teachers/precompute_openscene_logits.py --dataset matterport --repeats 5
       python scripts/teachers/precompute_mosaic3d_logits.py --dataset matterport
       python scripts/evaluation/evaluate_matterport.py --runs student_kd_agreement_e60

## Using a teacher wrapper

    import sys
    sys.path.insert(0, 'src/segmentation')
    from openscene_model import OpenSceneModel

    model = OpenSceneModel(
        dataset_name='scannet',
        config_path='external_src/segmentation/openscene/config/scannet/ours_openseg_pretrained.yaml',
        model_restore_path=None,
    )
    # sinput: MinkowskiEngine.SparseTensor from voxelized coordinates
    point_features = model.forward(sinput)   # [N_voxels, 768]

`scripts/teachers/` shows the full pipeline from scene to per-class logits
for each teacher.