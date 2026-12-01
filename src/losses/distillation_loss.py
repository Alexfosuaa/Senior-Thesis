import torch
import torch.nn.functional as F

def combine_teacher_targets(teacher_logits, temperature=0.25, teacher_class_weights=None):
    """
    Combine per-teacher [N, C] logits into one [N, C] target distribution.

    Logits are standardized per point before the softmax because the teachers'
    score scales differ. teacher_class_weights is an optional [T, C] tensor that
    sums to 1 over teachers; None gives equal weights.
    """
    probs = []
    for logits in teacher_logits:
        z = (logits - logits.mean(1, keepdim=True)) / (logits.std(1, keepdim=True) + 1e-6)
        probs.append(F.softmax(z / temperature, dim=1))
    # [T, N, C]
    probs = torch.stack(probs)

    if teacher_class_weights is None:
        return probs.mean(0)
    w = teacher_class_weights.to(probs.device)
    combined = (probs * w[:, None, :]).sum(0)
    return combined / combined.sum(1, keepdim=True).clamp(min=1e-8)

def distillation_loss(student_logits, teacher_logits, labels, valid_mask,
                      temperature=0.25, alpha=0.5, class_weights=None,
                      teacher_class_weights=None, return_parts=False,
                      class_weighted_kd=False, agreement_gated_kd=False, hinton_kd=False):
    """
    alpha * class-weighted CE on labeled points + (1 - alpha) * KL(target || student).

    The KL term is averaged over all points. class_weighted_kd weights labeled
    points by their class weight; agreement_gated_kd drops labeled points where
    the target's argmax disagrees with the label. Unlabeled points are always kept.

    With hinton_kd the student logits are also divided by temperature in the KL
    term, and the term is scaled by temperature^2.
    """
    if class_weighted_kd and agreement_gated_kd:
        raise ValueError('class_weighted_kd and agreement_gated_kd are mutually exclusive')
    if class_weighted_kd and class_weights is None:
        raise ValueError('class_weighted_kd requires class_weights')

    valid_mask = valid_mask.bool()
    hard_loss = F.cross_entropy(student_logits[valid_mask], labels[valid_mask].long(),
                                weight=class_weights)

    target = combine_teacher_targets(teacher_logits, temperature, teacher_class_weights)
    student = student_logits / temperature if hinton_kd else student_logits
    point_kl = F.kl_div(F.log_softmax(student, dim=1), target, reduction='none').sum(1)

    point_weights = torch.ones_like(point_kl)
    if agreement_gated_kd:
        point_weights = (~valid_mask | (target.argmax(1) == labels)).to(point_kl.dtype)
    elif class_weighted_kd:
        point_weights[valid_mask] = class_weights[labels[valid_mask].long()]
    soft_loss = (point_kl * point_weights).sum() / point_weights.sum().clamp(min=1e-8)

    if hinton_kd:
        soft_loss = soft_loss * temperature ** 2

    total = alpha * hard_loss + (1 - alpha) * soft_loss
    if return_parts:
        return total, hard_loss.detach(), soft_loss.detach()
    return total