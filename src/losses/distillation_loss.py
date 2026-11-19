import torch
import torch.nn.functional as F

def combine_teacher_targets(teacher_logits_list, temperature=4.0, eps=1e-6):
    '''
    Combines the three teachers' logits into one target, weighted equally.
    Each teacher's logits are standardized first (per point), so a teacher
    with naturally bigger numbers doesn't end up dominating the average.

    Arg(s):
        teacher_logits_list : list[torch.Tensor[float32]]
            list of [N, 20] per-point logits
        temperature : float
            softmax temperature, applied after standardizing
        eps : float
            tiny number to avoid dividing by zero
    Return(s):
        torch.Tensor[float32] : [N, 20] combined soft target (rows sum to 1)
    '''

    softened_probs = []

    for logits in teacher_logits_list:
        mean = logits.mean(dim=1, keepdim=True)
        std = logits.std(dim=1, keepdim=True).clamp_min(eps)
        standardized = (logits - mean) / std

        probs = torch.softmax(standardized / temperature, dim=1)
        softened_probs.append(probs)

    combined = torch.stack(softened_probs, dim=0).mean(dim=0)

    return combined

def distillation_loss(student_logits, teacher_logits_list, gt_labels, valid_mask,
                       temperature=4.0, alpha=0.5, class_weights=None):
    '''
    Hybrid training loss: a weighted combination of (a) supervised cross-entropy
    against ground-truth labels, on labeled points only, and (b) a distillation
    loss against the three teachers' combined, standardized soft target,
    computed over every point (labeled or not).

    Arg(s):
        student_logits : torch.Tensor[float32]
            [N, 20] student's raw per-point logits (T = 1)
        teacher_logits_list : list[torch.Tensor[float32]]
            list of three [N, 20] per-point teacher logits, same point order as student_logits
        gt_labels : torch.Tensor[int64]
            [N] ground-truth class index per point
        valid_mask : torch.Tensor[bool]
            [N] True where gt_labels is a real (non-ignore) label
        temperature : float
            softmax temperature for the distillation side
        alpha : float
            weight on the ground-truth loss; (1 - alpha) weights the distillation loss
    Return(s):
        torch.Tensor[float32] : scalar total loss
    '''

    # Ground-truth loss: only on points that have a label.
    hard_loss = F.cross_entropy(student_logits[valid_mask], gt_labels[valid_mask], weight=class_weights)

    # Distillation loss: how far the student's guess is from the combined
    # teacher target, across every point (no ground truth needed here).
    teacher_target = combine_teacher_targets(teacher_logits_list, temperature=temperature).detach()
    student_log_probs = torch.log_softmax(student_logits / temperature, dim=1)
    soft_loss = F.kl_div(student_log_probs, teacher_target, reduction='batchmean')

    # Per Hinton et al., soft-target gradients scale as 1/T^2, so this term is
    # scaled by T^2 to keep its contribution comparable as T is tuned.
    soft_loss = soft_loss * (temperature ** 2)

    total_loss = alpha * hard_loss + (1.0 - alpha) * soft_loss

    return total_loss