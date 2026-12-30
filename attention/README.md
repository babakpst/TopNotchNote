# Attention & FlashAttention samples

Code for the series at https://topnotchnote.com/attention/attention, one numbered folder per page.

| Folder | Page | Needs |
|---|---|---|
| `01_qkv_shapes/` | [Attention as Three Matrices: Q, K, V and Every Shape](https://topnotchnote.com/attention/qkv_shapes) | Python, PyTorch (CPU, CUDA or ROCm build) |
| `02_self_attention/` | [Self-Attention from Scratch: Loops, NumPy and PyTorch](https://topnotchnote.com/attention/self_attention) | Python, NumPy, PyTorch (CPU, CUDA or ROCm build) |
| `03_multi_head/` | [Multi-Head Attention: What the Heads Actually Do](https://topnotchnote.com/attention/multi_head) | Python, PyTorch, `transformers` (GPT-2 medium; CPU, CUDA or ROCm) |
| `04_causal_mask/` | [Causal Masking: Why a Decoder Can't Look Forward](https://topnotchnote.com/attention/causal_mask) | Python, PyTorch; `transformers` for the GPT-2 medium check (CPU, CUDA or ROCm) |
| `05_softmax_numerics/` | [Softmax Numerics: Why You Subtract the Max First](https://topnotchnote.com/attention/softmax_numerics) | Python, PyTorch; `transformers` for the GPT-2 medium check (CPU, CUDA or ROCm) |
| `06_memory_bill/` | [Attention's Memory Bill: The Bytes Behind the Math](https://topnotchnote.com/attention/memory_bill) | Python, PyTorch (counting runs anywhere; timings need a CUDA or ROCm GPU) |
| `07_wave64_tiles/` | [Wave64 and Your Tile Math](https://topnotchnote.com/attention/wave64_tiles) | Python (calculator, no GPU); a HIP compiler and a GPU for `block_shape.hip` |
| `08_mask_divergence/` | [The Causal Mask and Wavefront Divergence](https://topnotchnote.com/attention/mask_divergence) | a HIP compiler and a GPU for `mask_divergence.hip`; ROCm clang only (no GPU) for `mask_loops.cl` |

Every page uses the same running example: batch 8, 16 heads, sequence 4096, head size 64.
