<h1 align="center">Strict Causal Attention</h1>

<p align="center"><em>Does a token need to attend to itself?</em></p>

<p align="center">
  <a href="https://eniac-xi-wang.github.io/strict-causal-attention/">Project page</a> ·
  <a href="#results">Results</a> ·
  <a href="#training">Training</a> ·
  <a href="TRAINING.md">Training guide</a>
</p>

A decoder usually lets each token read its own value as well as those of earlier tokens. **Strict causal attention** removes the diagonal of the causal mask. The current token still produces a query, travels through the residual stream, and predicts the next token. Its attention head can now read only earlier keys and values in the same document.

![Vanilla and strict causal masks. At query position 3, vanilla admits keys 1, 2 and 3. Strict admits only keys 1 and 2.](docs/assets/causal-attention-masks.svg)

For each document segment, the first query has no history. We zero its attention output after the output projection, including the bias. For a segment of length *T*, the implementation uses FlashAttention’s bottom-right causal alignment with *T* queries and *T − 1* keys and values. The two model variants share their initialization, data order and token budget.

## Results

Across five GPT-2-style model sizes from **100M to 1.6B**, the strict model had slightly lower validation perplexity (PPL) in every reported pair on FineWeb-Edu and C4. Both variants were pretrained on FineWeb-Edu with a 2,048-token context. C4 measures transfer to a different corpus.

| Validation corpus, 1.6B model | Vanilla PPL ↓ | Strict PPL ↓ |
| --- | ---: | ---: |
| FineWeb-Edu | 12.201 | **12.180** |
| C4 | 20.236 | **20.211** |

![Relative PPL reduction on FineWeb-Edu and C4 for paired runs at 100M, 200M, 400M, 800M and 1.6B.](docs/assets/validation-ppl.svg)

The gap narrowed over training. At 800M parameters, vanilla PPL exceeded strict PPL by **0.46** after 500M training tokens and by **0.024** after 15.77B tokens. Zero-shot accuracy showed mixed results. Averaged equally over six tasks and then across two seeds, the strict-minus-vanilla changes were **−0.30, +0.35, −0.53 and +0.35 percentage points** at 100M, 200M, 400M and 800M, respectively.

The project page opens with an animated comparison of the two masks. It includes the original training curves, BOS attention maps and zero-shot results for the looped-attention experiment. The page works offline. [Open the project page](https://eniac-xi-wang.github.io/strict-causal-attention/)

## Training

The release includes paired training recipes for **200M, 400M, 800M and 1.6B** models. The 100M results above come from a separate run. The CLI uses `vanilla` for the standard mask and `df` (diagonal-free) for the strict mask.

| Recipe | Layers | Width | Heads | Tokens per variant |
| --- | ---: | ---: | ---: | ---: |
| [200M](configs/200m.json) | 12 | 1024 | 16 | 4,094,341,120 |
| [400M](configs/400m.json) | 17 | 1280 | 20 | 8,029,388,800 |
| [800M](configs/800m.json) | 25 | 1536 | 24 | 15,772,631,040 |
| [1.6B](configs/1.6b.json) | 30 | 2048 | 32 | 32,357,457,920 |

Use a Linux x86-64 host with Python 3.11, a CUDA 12.6-compatible driver and at least four allocated GPUs with BF16 FlashAttention support. Supply the prepared document pools under `data/` or set `DF_DATA_ROOT` to their common parent. The loader expects packed token records, document boundaries and validation windows. [Data layout and manifests](data/README.md)

```bash
# From the repository root, run vanilla and strict sequentially on four GPUs.
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash train.sh 200m

# Train the strict 400M model, or resume an interrupted run.
bash train.sh 400m df
bash train.sh 400m df --resume
```

With eight visible GPUs the launcher can train both variants concurrently, four GPUs per variant. The launcher reuses a matching Python environment or installs the pinned dependencies into a local virtual environment. The training loop uses Megatron Core, per-head Q/K RMSNorm, document-isolated FlashAttention and token-based learning-rate scheduling. [Pinned dependencies](requirements.txt)

Metrics and checkpoints are written under `runs/<size>/<vanilla|diagonal_free>/`. Set `DF_RUN_ROOT` to change the output location. To inspect the project page locally, open `docs/index.html` directly in a browser.

## License

The training code is available under the [MIT License](LICENSE).
