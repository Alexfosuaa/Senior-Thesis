
import sys

sys.path.insert(0, '.')



from src.student.student_mink_unet import SimpleStudentUNet



TEACHER_PARAMS = 15_564_960  # confirmed earlier via external_src MinkUNet18A



student = SimpleStudentUNet(in_channels=3, out_channels=768, D=3)

student_params = sum(p.numel() for p in student.parameters())



print(f'student params: {student_params:,}')

print(f'teacher params: {TEACHER_PARAMS:,}')

print(f'student / teacher: {student_params / TEACHER_PARAMS:.1%}')

