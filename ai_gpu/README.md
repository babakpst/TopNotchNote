# AI on GPUs samples

Code for https://topnotchnote.com/ai_gpu/ai_gpu, one script per page that measures something.

| Script | Page | Needs |
|---|---|---|
| `token_journey.py` | [One Token's Journey Through the GPU](https://topnotchnote.com/ai_gpu/token_journey) | PyTorch (CUDA or ROCm build), `transformers`, ~2 GB of GPU memory for GPT-2 medium in FP32 |
| `prefill_vs_decode.py` | [Prefill vs Decode: Why the First Token Is Different](https://topnotchnote.com/ai_gpu/prefill_vs_decode) | PyTorch (CUDA or ROCm build), `transformers`, ~2 GB of GPU memory for GPT-2 medium in FP32 |
| `tokens_per_second.py` | [Tokens per Second from First Principles](https://topnotchnote.com/ai_gpu/tokens_per_second) | PyTorch (CUDA or ROCm build), `transformers`; `--table-only` needs only PyTorch |
| `mfu.py` | [MFU: Is My Training Run Using the GPU Well?](https://topnotchnote.com/ai_gpu/mfu) | PyTorch (CUDA or ROCm build), `transformers` (builds small models, downloads nothing) |
| `training_vs_inference.py` | [Training vs Inference: Two Different Jobs for the Same GPU](https://topnotchnote.com/ai_gpu/training_vs_inference) | PyTorch (CUDA or ROCm build), `transformers` (builds small models, downloads nothing); `--skip-largest` for a fast run |
| `batch_size.py` | [What Batch Size Does to the GPU](https://topnotchnote.com/ai_gpu/batch_size) | PyTorch (CUDA or ROCm build), nothing to download; `--table-only` needs no GPU |
| `non_gemm_ops.py` | [The Ops That Aren't GEMM](https://topnotchnote.com/ai_gpu/non_gemm_ops) | PyTorch (CUDA or ROCm build), nothing to download; `count` needs no GPU |
