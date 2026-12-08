# Training Strict Causal Attention

The launcher uses `vanilla` for standard causal attention and `df` for strict causal attention. Vanilla can read the current position and earlier positions in the document. Strict can read only earlier positions. At the first position in each document segment, its attention output is zero, including the output projection bias. The paired runs use the same initial weights, training data order and token budget. [Mask comparison and experimental results](https://eniac-xi-wang.github.io/strict-causal-attention/)

All four recipes use Megatron Core, fixed-length packs of 2,048 tokens and document-isolated FlashAttention. Each layer applies LayerNorm before projecting the inputs to Q, K and V. PyTorch applies RMSNorm separately to Q and K across the 64 channels of each head. It computes RMS statistics in FP32 and casts the result back to BF16 before applying the learned gain. Each layer has separate Q and K gain vectors shared across heads, initialized to one, with `eps=1e-6`.

## Launch a run

Use a single Linux x86-64 machine with Python 3.11, a CUDA 12.6-compatible NVIDIA driver, and four or eight allocated GPUs that support BF16 FlashAttention. Place the three prepared data directories under `data/`, or set `DF_DATA_ROOT` to their common parent. [Data layout](data/README.md)

From the repository root, choose a model size. Each command runs both variants by default.

```bash
bash train.sh 200m
bash train.sh 400m
bash train.sh 800m
bash train.sh 1.6b
```

Set `CUDA_VISIBLE_DEVICES` to the GPUs allocated to the run. With four visible GPUs, vanilla and strict run sequentially. With eight, they run concurrently on the first and last four GPUs, respectively. If the variable is unset, the launcher reads the device list from `nvidia-smi`.

```bash
# Train the strict 400M model.
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh 400m df

# Resume the same run, or train all sizes in sequence.
bash train.sh 400m df --resume
bash train.sh all
```

The launcher reuses a matching Python environment when available. Set `DF_PYTHON` to an existing interpreter with the pinned dependencies, or use `PYTHON311` to select the interpreter for creating the local `.venv`. A new environment installs PyTorch `2.12.1+cu126`, Megatron Core `0.16.1` and the other [pinned dependencies](requirements.txt).

For clusters with per-GPU scheduling, set `DF_GPU_SCHEDULER` to your Python helper and specify GPUs by numeric index. The launcher invokes `python helper.py --gpu INDEX --lease FILE -- COMMAND ...`. The helper should run the command once the GPU is available and return its exit status.

## Training recipes

| Size | Layers | Hidden size | Heads | Sequences per GPU microbatch | Gradient accumulation steps | Tokens per variant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 200M | 12 | 1024 | 16 | 16 | 2 | 4,094,341,120 |
| 400M | 17 | 1280 | 20 | 16 | 2 | 8,029,388,800 |
| 800M | 25 | 1536 | 24 | 8 | 4 | 15,772,631,040 |
| 1.6B | 30 | 2048 | 32 | 4 | 8 | 32,357,457,920 |

All four sizes use the optimizer recipe from the 800M run with unfused Q/K RMSNorm. The global batch contains 128 sequences, giving 262,144 target tokens per full update. The learning rate rises linearly to `3e-4` over the first 2% of the training tokens, then follows a cosine decay to `2.5e-5`.

AdamW uses `betas=(0.9, 0.95)` and `eps=1e-8`. Weight decay of `0.1` applies to parameters with two or more dimensions. The global gradient norm is clipped at `1.0`. The initialization seed is `20261122` and the data-order seed is `20261121`. Parameter counts include the learned Q/K gains.

## Outputs and resuming

By default, each size writes to `runs/<size>/vanilla/` or `runs/<size>/diagonal_free/`. Set `DF_RUN_ROOT` to change the output root.

- `init.json` records the configuration and hashes of the initial weights and data order. `initial-dev.json` records validation negative log-likelihood (NLL) before the first update.
- `metrics.jsonl` records training NLL, valid target tokens, learning rate, gradient norm, clipping status and elapsed time for each step. Validation NLL (`dev_nll`) is recorded every 500 million tokens and at milestones. Both NLLs are weighted by valid target tokens. Perplexity is `exp(NLL)`.
- Every 1,000 steps and at each milestone, the trainer alternates between two recovery checkpoints. Each contains the model, optimizer, per-GPU random states and data cursor. Use `--resume` to continue from the latest saved checkpoint. By default, the launcher protects existing outputs from overwrite.
- The trainer also saves model weights when an update reaches 10%, 25%, 50%, 75% or 100% of the token budget. At the final budget, it writes `complete.json`.

## License

The code is available under the [MIT License](LICENSE). Supply your own training corpus.
