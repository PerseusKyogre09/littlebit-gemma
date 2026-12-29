# LittleBit Gemma Experiments

An independent, educational implementation and experimental investigation of
**LittleBit** and **LittleBit-2** sub-1-bit LLM compression concepts using
`google/gemma-3-270m-it` in a reproducible ROCm/PyTorch container.

This repository is an independent study and reproduction effort—it does **not**
claim a novel quantization algorithm or full reproduction of every result in
the original papers.

## References

- **LittleBit** (NeurIPS 2025): https://arxiv.org/abs/2506.13771
- **LittleBit-2** (ICML 2026 / PMLR v306):
  - Paper: https://arxiv.org/abs/2603.00042
  - Proceedings: https://proceedings.mlr.press/v306/lee26y.html
- **Official SamsungLabs implementation**: https://github.com/SamsungLabs/LittleBit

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
  latent factors and scales with Adam against captured calibration activations,
  supporting two reconstruction objectives:
  - `q_proj_mse` *(default)*: MSE at the raw query-projection output.
  - `q_norm_mse`: MSE after Gemma 3's frozen per-head query RMSNorm (`q_norm`).
- **Reconstruction-gap diagnostics** (`scripts/diagnose_reconstruction_gap.py`,
  `scripts/diagnose_attention_gap.py`): zero-retraining diagnostics introduced
  to trace how local `q_proj` reconstruction errors propagate through `q_norm`,
  RoPE, attention logits, softmax probabilities, value aggregation, `o_proj`,
  deeper transformer blocks, and final logits.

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

### Notes for CUDA and CPU Users

`Dockerfile` and `compose.yaml` are configured specifically for AMD ROCm
(`/dev/kfd`, `/dev/dri`, and a ROCm PyTorch base image). This repository has
only been tested on the ROCm setup above; CUDA and CPU environments are not
officially verified:

- **Unit tests (CPU)**: The `tests/` suite is pure PyTorch and can be run
  without Docker or a GPU in any Python 3.12 environment with PyTorch
  installed (`PYTHONPATH=src python -m unittest discover -s tests -v`).
- **GPU experiments on CUDA**: Requires a local PyTorch/CUDA installation with
  `pip install -r requirements.txt` and `PYTHONPATH=src` (or modifying
  `Dockerfile`/`compose.yaml` for a CUDA base image). Exact floating-point
  parity with ROCm BF16/FP32 reductions is not guaranteed.
- **CPU-only experiments**: Not recommended for full WikiText-2 evaluation
  (`292,280` tokens) due to runtime.

## Setup and Environment Validation

All Python packages are installed inside the Docker image, not in a host
environment. The Hugging Face cache is mounted from `~/.cache/huggingface`.

> **Gated Model Access**: `google/gemma-3-270m-it` is a gated Hugging Face
> repository. Before running `hf download`, you must accept the Gemma Terms of
> Use on the [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it)
> model page with your Hugging Face account and authenticate via `hf auth login`.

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
- `--objective`: reconstruction objective — `q_proj_mse` (default) or `q_norm_mse`.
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

# Output-aware QAT with LittleBit-2 Joint-ITQ + post-q_norm MSE (seed 42)
docker compose run --rm dev python scripts/experiment_gemma_qat_output.py \
  --seed 42 \
  --calibration-seed 42 \
  --dataset-revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --use-itq \
  --itq-iters 20 \
  --itq-seed 42 \
  --objective q_norm_mse \
  --checkpoint experiments/gemma-qproj-rank128-output-qat-itq-qnorm-seed42.pt \
  --result-path experiments/gemma-qproj-rank128-output-qat-itq-qnorm-seed42.json

# Evaluate any QAT checkpoint on WikiText-2 test perplexity
docker compose run --rm dev python scripts/experiment_gemma_qat_perplexity.py \
  --dataset-revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --checkpoint experiments/gemma-qproj-rank128-output-qat-itq-qnorm-seed42.pt \
  --result-path experiments/gemma-270m-littlebit-output-qat-itq-qnorm-seed42-wikitext2-ppl.json

# Run zero-retraining layer/attention diagnostics on existing checkpoints
# Prerequisite: requires all 10 paired QAT checkpoints (5 Standard q_proj + 5 ITQ q_proj)
# in experiments/. Run diagnose_reconstruction_gap.py first; diagnose_attention_gap.py
# reads experiments/phase9_2-reconstruction-gap-diagnostics.json produced by it.
docker compose run --rm dev python scripts/diagnose_reconstruction_gap.py
docker compose run --rm dev python scripts/diagnose_attention_gap.py
```

## Experimental Results Summary

All compression experiments below target **`model.layers.0.self_attn.q_proj`**
(`1024 × 640`, rank `128`) on `google/gemma-3-270m-it`
(`ac82b4e820549b854eebf28ce6dedaf9fdfa17b3`), calibrated on `6,144` train /
`2,048` validation tokens from `Salesforce/wikitext` (`wikitext-2-raw-v1`,
commit `b08601e04326c79dfdd32d625aee71d232d685c3`, 500 Adam steps, `lr=0.001`,
batch size `256`), and evaluated on the full WikiText-2 `test` split
(`context_length=2048`, `stride=512`, `292,280` scored tokens, BF16):

- **Uncompressed BF16 Baseline**: PPL `44.964999` (mean NLL `3.805884`).
- **Weight-Only STE QAT**: PPL `50.743851` (mean NLL `3.926790`).
- **Calibration Sensitivity** (`seed=42`, `cal = 42, 101, 202, 303, 404`): PPL `46.204590 ± 0.074587`.

### Complete 2×2 Paired Comparison (Initialisation × Objective, WikiText-2 PPL)

| Seed | Standard `q_proj` | Standard `q_norm` | ITQ `q_proj` | ITQ `q_norm` |
|---:|---:|---:|---:|---:|
| 7 | `45.698849` | `45.646694` | `46.247783` | `45.824241` |
| 21 | `46.573596` | `45.264559` | `46.725130` | `46.036725` |
| 42 | `46.237175` | `45.740329` | `46.563181` | `45.748965` |
| 100 | `46.140801` | `46.154581` | `46.441170` | `45.970028` |
| 123 | `45.641893` | `46.484562` | `46.277633` | `45.383290` |
| **Mean ± SD** | **`46.058463 ± 0.389529`** | **`45.858145 ± 0.472019`** | **`46.450979 ± 0.199488`** | **`45.792650 ± 0.255694`** |

- **Joint-ITQ (`q_norm − q_proj`)**: `-0.658330 ± 0.206804` PPL, improving **5/5** seeds.
- **Standard LittleBit (`q_norm − q_proj`)**: `-0.200317 ± 0.786257` PPL, improving **3/5** seeds.
- **ITQ vs Standard under `q_proj_mse`**: `+0.392517 ± 0.196604` PPL (ITQ worse in 5/5 seeds).
- **ITQ vs Standard under `q_norm_mse`**: `-0.065496 ± 0.680671` PPL (approximately tied on mean, with ~2× lower SD for ITQ).
- **Descriptive interaction (DiD)**: `(ITQ q_norm − ITQ q_proj) − (Std q_norm − Std q_proj) = -0.458012 ± 0.840733` (negative in 4/5 seeds; descriptive only, not statistically significant).

### Key Findings

1. **Reconstruction–behaviour gap**: Under `q_proj_mse`, Joint-ITQ reduced initial reconstruction MSE by ~46% and final validation MSE by ~6.6%, yet worsened WikiText-2 PPL in all 5 seeds (`+0.393` PPL). Diagnostics (`diagnose_reconstruction_gap.py`, `diagnose_attention_gap.py`) showed this advantage largely disappeared after Gemma 3's per-head `q_norm` and reversed at attention-logit computation.
2. **Post-`q_norm` supervision**: Supervising after frozen `q_norm` improved Joint-ITQ PPL in all 5/5 seeds (`-0.658` PPL), had a less consistent effect on Standard LittleBit (3/5 seeds, `-0.200` PPL), and left both initialisations approximately tied on mean PPL (`45.793` vs `45.858`).
3. **Proxy mismatch**: Both `q_norm_mse` groups had 3–7× higher raw `q_proj` MSE (`130.6` and `293.0` vs `39–42`) yet achieved lower mean perplexity, confirming raw projection MSE alone is not a reliable standalone predictor of downstream PPL here.

## Limitations

- **Single model & single projection**: Only `google/gemma-3-270m-it` and `model.layers.0.self_attn.q_proj` (`655,360` parameters, **~0.244%** of the `268,098,176` total parameters) were tested.
- **Unpacked FP32 latent storage vs theoretical packed storage**: For a
  `1024 × 640` projection at rank `128`, a packed 1-bit representation of
  `U_q` and `V_q` plus scaling vectors would theoretically require `~0.372`
  bits/param (`30,464 B`, FP16/BF16 scales) or `~0.419` bits/param
  (`34,304 B`, FP32 scales). In this repository, checkpoints store unpacked
  FP32 `U` and `V` tensors (`859,648 B` tensor payload, `~10.49` bits/param,
  `~865 KiB` `.pt` file); actual packed 1-bit storage is **not** implemented.
- **No custom inference kernels**: Forward passes execute via standard PyTorch floating-point matrix multiplications on dequantized $\pm 1$ tensors.
- **No whole-model compression or speedup**: Neither whole-model memory reduction nor inference speedup has been demonstrated.
- **Descriptive sample size**: Five paired seeds provide descriptive evidence, not formal statistical significance, and results should not be generalised to other models or projections without further experiments.

## Project Layout

```text
configs/          Experiment configuration files
docs/             Reproducibility notes and consolidated technical findings
experiments/      Local experiment outputs and checkpoints (Git-ignored)
locks/            Container environment lock artifacts
scripts/          Baseline, evaluation, and QAT experiment scripts
src/littlebit/    Core LittleBit / Joint-ITQ research package
tests/            Unit test suite
```

See [docs/phase10-technical-findings.md](docs/phase10-technical-findings.md)
for the full consolidated technical report of Phases 8–9.

## License and Third-Party Terms

- **Original code in this repository**: Licensed under the [MIT License](LICENSE).
- **Gemma 3 270M (`google/gemma-3-270m-it`)**: Governed by the
  [Gemma Terms of Use](https://ai.google.dev/gemma/terms) (not redistributed here).
- **WikiText-2 (`Salesforce/wikitext`)**: Distributed under
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- **LittleBit / LittleBit-2**: Independent educational implementation; all
  credit for the original algorithms belongs to the Samsung Research authors
  ([LittleBit](https://arxiv.org/abs/2506.13771),
  [LittleBit-2](https://arxiv.org/abs/2603.00042),
  [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit)).
