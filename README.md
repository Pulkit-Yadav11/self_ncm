# Building NCM from Scratch

An educational implementation of **Neural Compression Models (NCM)** using PyTorch, inspired by the paper and official implementation from [HazyResearch/NCM](https://github.com/HazyResearch/ncm).

The goal is to understand and implement the NCM architecture step by step, investigate its design choices, and eventually train and evaluate it on the LM1B dataset.

> **Status:** Work in Progress 🚧

## Current Progress

### 1. Dataset Preparation
- [x] Downloaded LM1B dataset files.
- [x] Loaded tokenized sequences using NumPy memory mapping.
- [x] Implemented a PyTorch Dataset class.
- [x] Verified training and validation data shapes.
- [x] Verified sequence length (128) and vocabulary size (30,522).

### 2. Tokenizer Architecture

**Encoder**
- [x] Token embeddings.
- [x] Learnable positional embeddings.
- [x] Multi-head self-attention.
- [x] Feed-forward network.
- [x] Transformer encoder blocks.

**Residual Vector Quantization**
- [x] Separate codebooks for multiple quantization levels.
- [x] EMA-based codebook updates.
- [x] Residual-based coarse-to-fine quantization.
- [x] Downsampling and upsampling between levels.
- [x] Cumulative reconstruction.
- [x] Cutoff-based reconstruction selection.
- [x] Cumulative VQ loss.
- [x] Gradient-flow and codebook-stability smoke tests.

**Decoder**
- [x] Transformer-based decoder.
- [x] Final vocabulary projection.
- [x] Reconstruction logits.

### 3. Current Quantizer Test Configuration

| Parameter | Value |
|---|---:|
| Batch size | 2 |
| Sequence length | 128 |
| Embedding dimension | 64 |
| Codebook size | 128 |
| Quantization levels | 3 |
| Level lengths | 1, 32, 128 |

Latest smoke test:
- VQ Loss: approximately 2.09
- Codebook values finite and stable.
- Codebooks do not require gradients.
- Encoder receives gradients.
- Output reconstruction shape: `(2, 128, 64)`.

*These are random-input smoke-test results, not trained model results.*

## Project Structure

```text
self_ncm/
│
├── tokenizer/
│   ├── encoder.py
│   ├── quantizer.py
│   ├── decoder.py
│   └── tokenizer.py
│
├── generator/
│   ├── embeddings.py
│   ├── attention.py
│   ├── transformer.py
│   ├── conditioning.py
│   └── generator.py
│
├── training/
│   ├── lm1b_dataset.py
│   ├── train_tokenizer.py
│   ├── train_generator.py
│   └── train_joint.py
│
├── inference/
├── evaluation/
├── experiments/
├── data/
│   └── lm1b/
│
└── main.py
```

## What's Next?

### Phase 1: Complete Tokenizer Training
- [ ] Finalize tokenizer loss and training loop.
- [ ] Train tokenizer on LM1B.
- [ ] Monitor reconstruction loss and codebook utilization.
- [ ] Evaluate reconstruction quality.
- [ ] Save and reload trained tokenizer checkpoints.

### Phase 2: Implement NCM Generator
- [ ] Implement level-wise code embeddings.
- [ ] Implement conditioning on previous quantization levels.
- [ ] Implement Transformer-based code prediction.
- [ ] Implement parallel prediction within each level.
- [ ] Implement generator training objective.

### Phase 3: Training & Integration
- [ ] Train generator using tokenizer-generated code IDs.
- [ ] Integrate tokenizer and generator.
- [ ] Implement complete generation pipeline.
- [ ] Experiment with joint training.

### Phase 4: Evaluation & Experiments
- [ ] Evaluate generative perplexity.
- [ ] Compare different quantization level configurations.
- [ ] Investigate codebook utilization and reconstruction quality.
- [ ] Experiment with level scheduling and quantization strategies.
- [ ] Compare results against the original NCM implementation.

## Tech Stack

- Python 3.10
- PyTorch
- NumPy
- LM1B Dataset
- CUDA

## Reference

- [Original NCM Repository – HazyResearch](https://github.com/HazyResearch/ncm)
- [Neural Compression Models – Research Paper](https://arxiv.org/abs/2610.14162)

## Disclaimer

This repository is an independent, educational implementation built incrementally to understand NCM architecture and its underlying mechanisms. It is currently under development and is not yet a faithful or complete reproduction of the original implementation.