
from huggingface_hub import hf_hub_download

files = [
    "lm1b/train_bert_30522.bin",
    "lm1b/train_bert_30522_offsets.npy",
    "lm1b/valid_bert_30522.bin",
    "lm1b/valid_bert_30522_offsets.npy",
]

for filename in files:
    path = hf_hub_download(
        repo_id="hazyresearch/ncm-datasets",
        repo_type="dataset",
        filename=filename,
        local_dir="data"
    )
    print("Downloaded:", path)
