"""
Print the student's parameter count relative to OpenScene's MinkUNet18A.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.student.student_mink_unet import SimpleStudentUNet

# MinkUNet18A, counted from external_src/segmentation/openscene
TEACHER_PARAMS = 15_564_960

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width_mult', type=float, default=1.0)
    args = parser.parse_args()

    student = SimpleStudentUNet(in_channels=3, D=3, width_mult=args.width_mult)
    n_params = sum(t.numel() for t in student.parameters())
    print(f'student params: {n_params:,}')
    print(f'teacher params: {TEACHER_PARAMS:,}')
    print(f'student / teacher: {n_params / TEACHER_PARAMS:.1%}')

if __name__ == '__main__':
    main()