
import torch
import torch.nn as nn


class ConditioningCorruption(nn.Module):

    def __init__(
        self,
        num_levels,
        codebook_sizes,
        start_rate=1.0,
        end_rate=0.0
    ):
        super().__init__()

        if num_levels < 1:
            raise ValueError("num_levels must be at least 1")

        if not 0.0 <= start_rate <= 1.0:
            raise ValueError("start_rate must be between 0 and 1")

        if not 0.0 <= end_rate <= 1.0:
            raise ValueError("end_rate must be between 0 and 1")

        if isinstance(codebook_sizes, int):
            codebook_sizes = [codebook_sizes] * num_levels

        if len(codebook_sizes) != num_levels:
            raise ValueError("One codebook size is required per level")

        self.num_levels = num_levels
        self.codebook_sizes = codebook_sizes

        #linearly decrease coruption rates
        self.rates = torch.linspace(
            start_rate,
            end_rate,
            steps=num_levels
        ).tolist()

    def forward(self, clean_code_ids):

        if len(clean_code_ids) != self.num_levels:
            raise ValueError("Number of code levels does not match")

        corrupted_code_ids = []

        for level_id, clean_ids in enumerate(clean_code_ids):

            codebook_size = self.codebook_sizes[level_id]
            corruption_rate = self.rates[level_id]

            if codebook_size < 1:
                raise ValueError("Codebook size must be positive")

            if clean_ids.numel() > 0:
                if clean_ids.min() < 0 or clean_ids.max() >= codebook_size:
                    raise ValueError(
                        f"Invalid code ID in level {level_id + 1}"
                    )

            #start with a copy of  clean ids
            corrupted_ids = clean_ids.clone()

            if corruption_rate == 0.0 or codebook_size == 1:
                corrupted_code_ids.append(corrupted_ids)
                continue

            #select positions to corrupt
            corruption_mask = (
                torch.rand(
                    clean_ids.shape,
                    device=clean_ids.device
                ) < corruption_rate
            )

            #sample a different code uniformly from the same codebook
            random_ids = torch.randint(
                low=0,
                high=codebook_size - 1,
                size=clean_ids.shape,
                device=clean_ids.device
            )

            #shift sampled ids to exclude the original id
            random_ids = random_ids + (
                random_ids >= clean_ids
            ).long()

            corrupted_ids[corruption_mask] = random_ids[corruption_mask]

            corrupted_code_ids.append(corrupted_ids)

        return corrupted_code_ids
