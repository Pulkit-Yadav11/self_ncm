
import torch
import torch.nn.functional as F


def ncm_generator_loss(level_logits, target_code_ids, alpha=0.0):
    """
    Calculate the weighted NCM generator loss.

    Args:
        level_logits: List of tensors, one per level.
                      Each tensor has shape (B, L_k, V).
        target_code_ids: List of clean code ID tensors.
                         Each tensor has shape (B, L_k).
        alpha: Controls weighting across hierarchy levels.

    Returns:
        total_loss: Weighted loss across all levels.
        level_losses: Dictionary containing each level's loss.
    """

    if len(level_logits) != len(target_code_ids):
        raise ValueError("Logits and targets must have the same number of levels")

    num_levels = len(level_logits)

    if num_levels == 0:
        raise ValueError("At least one hierarchy level is required")

    level_lengths = [logits.size(1) for logits in level_logits]

    if any(logits.size(0) != target.size(0)
           or logits.size(1) != target.size(1)
           for logits, target in zip(level_logits, target_code_ids)):
        raise ValueError("Logit and target shapes do not match")

    denominator = sum(
        length ** (1 - alpha)
        for length in level_lengths
    )

    total_loss = level_logits[0].new_zeros(())
    level_losses = {}

    for level_id, (logits, targets, length) in enumerate(
        zip(level_logits, target_code_ids, level_lengths)
    ):

        #cross entropy for every code position
        position_losses = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none"
        )

        #restore (B, L) & sum across positions
        position_losses = position_losses.reshape(
            targets.size(0),
            length
        )

        level_loss = position_losses.sum(dim=1).mean()

        #paper's level weight
        weight = (length ** (-alpha)) / denominator

        weighted_level_loss = weight * level_loss

        total_loss = total_loss + weighted_level_loss

        level_losses[f"L{level_id + 1}"] = level_loss.detach()

    return total_loss, level_losses
