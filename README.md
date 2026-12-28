# LittleBit Gemma Experiments

An independent, educational implementation and experimental investigation of
**LittleBit** and **LittleBit-2** sub-1-bit LLM compression concepts using
`google/gemma-3-270m-it` in a reproducible ROCm/PyTorch container.

This repository is an independent study and reproduction effort—it does **not**
claim a novel quantization algorithm or full reproduction of every result in
the original papers.

## References

- **LittleBit** (NeurIPS 2025) & **LittleBit-2** (ICML 2026 / PMLR v306):
  - LittleBit-2 paper: https://arxiv.org/abs/2603.00042
  - LittleBit-2 proceedings: https://proceedings.mlr.press/v306/lee26y.html
  - Official SamsungLabs implementation: https://github.com/SamsungLabs/LittleBit

## Implemented Pipeline

The core package under `src/littlebit/` implements the single-projection
factorized binary pipeline:

- **Low-rank SVD decomposition** (`src/littlebit/decomposition.py`): exact
  truncated balanced SVD ($W \approx U V$, promoting `bf16`/`fp16` to `fp32`).
- **LittleBit-2 Joint-ITQ latent rotation** (`src/littlebit/rotation.py`):
  optional shared orthogonal rotation $R \in O(r)$ computed on $[U; V^\top]$
  via alternating binary projection and Orthogonal Procrustes updates, applied
  after SVD and before scaling ($U_{\text{rot}} = UR$, $V_{\text{rot}} = R^\top V$)
  with zero inference overhead.
- **Rank-1 magnitude scaling** (`src/littlebit/scaling.py`): dual rank-1 SVD
  scaling vectors $(u_1, u_2, v_1, v_2)$ initialized from $|U|$ and $|V|$.
  *(Residual compensation is not implemented.)*
- **Binary factor quantization & STE** (`src/littlebit/quantization.py`,
  `src/littlebit/ste.py`): deterministic `{-1, +1}` sign quantization with
  `STEBinary` (and `SmoothSign`) straight-through estimators.
- **Factored forward pass** (`src/littlebit/forward.py`, `src/littlebit/layer.py`):
  evaluates $((((x \odot v_2) V_q^\top) \odot (v_1^\top \odot u_2)) U_q^\top) \odot u_1$.
- **Output-aware QAT** (`scripts/experiment_gemma_qat_output.py`): optimizes
  latent factors and scales with Adam against layer output-reconstruction MSE
  on captured calibration activations.

## Hardware and Software Target

The documented test machine is:

- AMD Radeon RX 9060 XT (16 GB VRAM)
- AMD Ryzen 5 7500F
- 16 GB system RAM
- Omarchy on Arch Linux

The container is built from
`rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.9.1` with pinned
Hugging Face dependencies in `requirements.txt`. Host GPU access requires a
working AMDGPU/ROCm driver and Docker access to `/dev/kfd` and `/dev/dri`.

## Setup and Environment Validation

All Python packages are installed inside the Docker image, not in a host
environment. The Hugging Face cache is mounted from `~/.cache/huggingface`.

```bash
# Build the container
docker compose build

# Validate ROCm GPU access, matmul, autograd, and SVD
docker compose run --rm dev python scripts/check_environment.py

# Authenticate with Hugging Face and download Gemma 3 270M (pinned revision)
docker compose run --rm dev hf auth login
docker compose run --rm dev hf download google/gemma-3-270m-it \
  --revision ac82b4e820549b854eebf28ce6dedaf9fdfa17b3
```

## Running Unit Tests

```bash
docker compose run --rm dev python -m unittest discover -s tests -v
```

## Running Experiments

### 1. Uncompressed BF16 Baselines

```bash
# Generation baseline
docker compose run --rm dev python scripts/run_baseline.py \
  --model-id google/gemma-3-270m-it \
  --revision ac82b4e820549b854eebf28ce6dedaf9fdfa17b3 \
  --max-new-tokens 32 \
  --output experiments/gemma-270m-bf16-baseline.json

# WikiText-2 sliding-window perplexity baseline
docker compose run --rm dev python scripts/evaluate_perplexity.py \
  --model-id google/gemma-3-270m-it \
  --revision ac82b4e820549b854eebf28ce6dedaf9fdfa17b3 \
  --dataset-revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --output experiments/gemma-270m-bf16-wikitext2-ppl.json
```

### 2. Output-Aware QAT (Baseline LittleBit & Joint-ITQ)

Key CLI options for `scripts/experiment_gemma_qat_output.py`:

- `--seed`: training/minibatch RNG seed (default `42`).
- `--calibration-seed`: calibration document-shuffle seed (defaults to `--seed`).
- `--dataset-revision`: pinned WikiText-2 commit SHA (default `b08601e04326c79dfdd32d625aee71d232d685c3`).
- `--use-itq`: enable LittleBit-2 Joint-ITQ latent rotation after SVD and before scaling.
- `--itq-iters`: number of Joint-ITQ alternating iterations (default `20`).
- `--itq-seed`: RNG seed for Joint-ITQ orthogonal initialization (defaults to `--seed`).
- `--checkpoint`, `--result-path`: output paths for the `.pt` checkpoint and `.json` metrics.

```bash
# Baseline output-aware QAT (seed 42)
docker compose run --rm dev python scripts/experiment_gemma_qat_output.py \
  --seed 42 \
  --calibration-seed 42 \
  --dataset-revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --checkpoint experiments/gemma-qproj-rank128-output-qat-seed42.pt \
  --result-path experiments/gemma-qproj-rank128-output-qat-seed42.json

# Output-aware QAT with LittleBit-2 Joint-ITQ (seed 42)
docker compose run --rm dev python scripts/experiment_gemma_qat_output.py \
  --seed 42 \
  --calibration-seed 42 \
  --dataset-revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --use-itq \
  --itq-iters 20 \
  --itq-seed 42 \
  --checkpoint experiments/gemma-qproj-rank128-output-qat-itq-seed42.pt \
  --result-path experiments/gemma-qproj-rank128-output-qat-itq-seed42.json

# Evaluate any QAT checkpoint on WikiText-2 test perplexity
docker compose run --rm dev python scripts/experiment_gemma_qat_perplexity.py \
  --dataset-revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --checkpoint experiments/gemma-qproj-rank128-output-qat-itq-seed42.pt \
  --result-path experiments/gemma-270m-littlebit-output-qat-itq-seed42-wikitext2-ppl.json
```

## Experimental Results Summary

All compression experiments below target **`model.layers.0.self_attn.q_proj`**
(`1024 × 640`, rank `128`) on `google/gemma-3-270m-it` (`ac82b4e8...`),
evaluated on `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test`, commit
`b08601e0...`, `context_length=2048`, `stride=512`, `292,280` tokens, BF16):

| Method | Seeds | Init Val MSE | Final Val MSE | WikiText-2 PPL (Mean ± Std) |
|---|---|---:|---:|---:|
| Uncompressed BF16 Baseline | — | — | — | `44.964999` |
| Weight-Only STE QAT | 1 | — | — | `50.743851` |
| Output-Aware QAT (LittleBit) | 5 (`7, 21, 42, 100, 123`) | `375.80 ± 3.79` | `42.10 ± 1.47` | `46.058 ± 0.390` |
| Output-Aware QAT (Cal Sensitivity, `seed=42`) | 5 (`cal = 42, 101, 202, 303, 404`) | — | `42.57 ± 0.84` | `46.205 ± 0.075` |
| Output-Aware QAT + Joint-ITQ (`n_iter=20`) | 5 (`7, 21, 42, 100, 123`) | `203.00 ± 7.11` | `39.33 ± 1.46` | `46.451 ± 0.199` |

- **Output-aware vs weight-only QAT**: Output-aware QAT substantially reduced
  WikiText-2 perplexity degradation relative to weight-only QAT (`46.06` vs `50.74`).
- **Calibration sensitivity**: Holding the training seed fixed at `42` and
  varying only the WikiText-2 calibration draw yielded tight perplexity
  variance (`±0.075` PPL), indicating that minibatch/training randomness
  dominated the 5-seed spread.
- **Joint-ITQ paired comparison**: Across all five paired seeds (`7, 21, 42, 100, 123`),
  Joint-ITQ reduced initial validation output MSE by ~46% and final validation
  output MSE by ~6.6%, **but worsened WikiText-2 test perplexity in all five
  paired seeds** (mean paired difference `+0.393 ± 0.197` PPL, range `+0.152`
  to `+0.636`).

## Limitations

- **Single-projection scope**: Current experiments compress only
  `model.layers.0.self_attn.q_proj` (`655,360` parameters, **~0.244%** of
  Gemma 3 270M's `268,098,176` parameters).
- **Unpacked FP32 latent storage**: Checkpoints store unpacked FP32 `U` and `V`
  tensors (~`864 KiB` per layer); actual packed 1-bit storage is **not**
  implemented.
- **No custom inference kernels**: Forward passes execute via standard PyTorch
  floating-point matrix multiplications on dequantized $\pm 1$ tensors.
- **No whole-model compression or speedup**: Neither whole-model memory
  reduction nor inference speedup has been demonstrated.

## Project Layout

```text
configs/          Experiment configuration files
docs/             Reproducibility notes
experiments/      Local experiment outputs and checkpoints (Git-ignored)
locks/            Container environment lock artifacts
scripts/          Baseline, evaluation, and QAT experiment scripts
src/littlebit/    Core LittleBit / Joint-ITQ research package
tests/            Unit test suite
```
