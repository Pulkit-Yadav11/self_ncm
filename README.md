# Building NCM from Scratch

An independent PyTorch implementation of [Next Concept Modelling:(NCM)](https://arxiv.org/abs/2610.14162), inspired by the research and official implementation from [HazyResearch](https://github.com/HazyResearch/ncm).

The project focuses on understanding and implementing the NCM architecture from scratch,including multiscale vector quantization,hierarchical representations,and parallel code prediction.

## Architecture

```text
Input Sequence
      |
      v
    Encoder
      |
      v
Multiscale Vector Quantization
      |
      v
  Discrete Codes
      |
      v
 NCM Generator
      |
      v
 Predicted Codes
      |
      v
    Decoder
      |
      v
Output Sequence
```

## Components

- **Tokenizer:** Transformer-based encoder and decoder for converting input sequences into discrete multiscale representations.
- **Vector Quantizer:** Residual vector quantization with separate codebooks,EMA updates,and coarse-to-fine reconstruction.
- **Generator:** Transformer-based architecture with level-wise conditioning and parallel code prediction.
- **Attention:** Configurable hierarchical attention patterns for interactions between quantization levels.

## Model Configuration


### Tokenizer

| Parameter | Value |
|---|---:|
| Embedding dimension | 256 |
| Attention heads | 8 |
| Feed-forward hidden dimension | 1,024 |
| Encoder layers | 1 |
| Decoder layers | 1 |
| Codebook size | 512 |
| Number of quantization levels | 3 |
| Level lengths | [1, 32, 128] |
| Decoder dropout | 0.1 |
| Decoder positional embeddings | Disabled |
| Decoder compression factor | 1 |

### Vector Quantizer

| Parameter | Value |
|---|---:|
| Quantization method | Residual VQ |
| Codebook updates | EMA |
| Commitment cost | 0.25 |
| EMA decay | 0.99 |
| Numerical stability epsilon | 1e-5 |
| Codebooks | Separate per level |

### Generator

| Parameter | Configuration |
|---|---|
| Architecture | Transformer |
| Embedding dimension | 256 |
| Attention heads | 8 |
| Feed-forward hidden dimension | 1,024 |
| Transformer layers | 1 |
| Codebook size | 512 |
| Quantization levels | 3 |
| Level lengths | [1, 32, 128] |
| Dropout | 0.1 |
| Attention pattern | Block diagonal |
| Prediction heads | Independent per level |
| Conditioning | Previous reconstructions |

*Generator dimensions and level configuration describe the current working configuration; dropout and attention pattern are constructor defaults.*

## Attention Patterns

The generator supports two hierarchical attention configurations:

- **Block Diagonal:** Each quantization level attends only to positions within the same level.
- **Block Causal:** Each level attends to itself and all preceding levels.


## Tech Stack

- Python 3.10
- PyTorch
- NumPy
- CUDA

## References

- [Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation — Research Paper](https://arxiv.org/abs/2610.14162)
- [Original NCM Implementation — HazyResearch](https://github.com/HazyResearch/ncm)

