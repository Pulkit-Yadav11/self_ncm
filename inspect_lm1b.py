
import numpy as np
from pathlib import Path

data_dir = Path("data/lm1b")

for split in ["train", "valid"]:

    token_path = data_dir / f"{split}_bert_30522.bin"
    offset_path = data_dir / f"{split}_bert_30522_offsets.npy"

    offsets = np.load(offset_path)

    print(f"\n{split.upper()}")
    print("Token file size:", token_path.stat().st_size, "bytes")
    print("Offsets shape:", offsets.shape)
    print("Offsets dtype:", offsets.dtype)
    print("First 10 offsets:", offsets[:10])
    print("Last offset:", offsets[-1])



# Inspect validation token stream
tokens = np.memmap(
    data_dir / "valid_bert_30522.bin",
    dtype=np.uint16,
    mode="r"
)

print("\nTOKEN INSPECTION")
print("Total tokens:", len(tokens))
print("First 20 token IDs:", tokens[:20].tolist())
print("Minimum token ID:", tokens.min())
print("Maximum token ID:", tokens.max())
