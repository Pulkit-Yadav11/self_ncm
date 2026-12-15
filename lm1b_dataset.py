
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


class LM1BDataset(Dataset):

    def __init__(self, data_dir, split="train"):

        data_dir = Path(data_dir)

        token_path = data_dir / f"{split}_bert_30522.bin"
        offset_path = data_dir / f"{split}_bert_30522_offsets.npy"

        # Memory-map the token file instead of loading it entirely.
        self.tokens = np.memmap(
            token_path,
            dtype=np.uint16,
            mode="r"
        )

        self.offsets = np.load(offset_path)

        # Each pair of consecutive offsets defines one sequence.
        self.num_sequences = len(self.offsets) - 1

        self.sequence_length = int(
            self.offsets[1] - self.offsets[0]
        )

        assert self.offsets[0] == 0
        assert self.offsets[-1] == len(self.tokens)
        assert self.sequence_length == 128

    def __len__(self):
        return self.num_sequences

    def __getitem__(self, index):

        start = self.offsets[index]
        end = self.offsets[index + 1]

        sequence = self.tokens[start:end].astype(np.int64)

        return torch.tensor(sequence, dtype=torch.long)


if __name__ == "__main__":

    dataset = LM1BDataset("data/lm1b", split="train")

    print("Dataset size:", len(dataset))
    print("Sequence length:", dataset.sequence_length)

    sample = dataset[0]

    print("Sample shape:", sample.shape)
    print("First 20 tokens:", sample[:20].tolist())

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True
    )

    batch = next(iter(loader))

    print("Batch shape:", batch.shape)
    print("Batch dtype:", batch.dtype)
