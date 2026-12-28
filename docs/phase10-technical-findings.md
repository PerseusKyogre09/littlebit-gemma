# LittleBit-Gemma — Technical Findings Consolidation (Phases 8–9)

> **Scope & Attribution**: This document consolidates an independent, educational implementation and empirical investigation of **LittleBit** (NeurIPS 2025) and **LittleBit-2** (ICML 2026) concepts applied to `google/gemma-3-270m-it`. It does **not** claim a novel quantization algorithm, whole-model compression, or inference speedup. Every numerical result below is traced directly to local experiment artefacts in `experiments/`.

---

## 1. Project Overview

- **Background**: **LittleBit** (`arXiv:2506.13771`, NeurIPS 2025) and **LittleBit-2** (`arXiv:2603.00042`, ICML 2026 / PMLR v306) by Samsung Research investigate sub-1-bit LLM weight compression via low-rank binary latent factorization, dual rank-1 magnitude scaling, and (in LittleBit-2) Joint Iterative Quantization (Joint-ITQ) latent rotation.
- **Objectives & Scope**: Build a clean, testable, ROCm-containerized implementation of the core factorized binary layer and Joint-ITQ rotation, then conduct controlled single-projection experiments on `google/gemma-3-270m-it` to study seed stability, calibration sensitivity, latent rotation, and the relationship between local reconstruction error and downstream perplexity.
- **Why Gemma 3 270M**: Compact enough (`268,098,176` parameters, `511.36 MiB` BF16) to run full WikiText-2 sliding-window evaluations (`292,280` tokens) in ~70 seconds on a single consumer AMD RX 9060 XT (16 GB VRAM), while exhibiting modern transformer architecture features—including **per-head query/key RMSNorm (`q_norm`/`k_norm`)**, 4:1 Grouped-Query Attention (GQA), and RoPE.
- **What Is Reproduced vs Not Reproduced**:
  - *Reproduced*: Balanced truncated SVD factorization, deterministic `{-1, +1}` binarization, rank-1 dual magnitude scaling, `STEBinary` / `SmoothSign` autograd surrogates, LittleBit-2 Joint-ITQ orthogonal rotation (`[U; V.T]`), and single-layer output-aware QAT (both raw `q_proj` and post-`q_norm` MSE).
  - *Not reproduced*: Full-model end-to-end knowledge-distillation QAT, residual compensation, `SmoothSign`-based full training, randomized `svd_lowrank` initialization, bit-packed 1-bit storage, and custom sub-1-bit inference kernels.

---

## 2. Implementation Architecture

### Core Package (`src/littlebit/`)
- [decomposition.py](file:///home/perseuskyogre/Projects/littlebit-gemma/src/littlebit/decomposition.py):
  - `low_rank_svd(weight, rank)`: Promotes `bf16`/`fp16` to `fp32`, computes exact thin SVD $W = \bar{U}\Sigma\bar{V}^\top$, and returns balanced factors $U = \bar{U}_{:,:r}\Sigma_{:r}^{1/2} \in \mathbb{R}^{m \times r}$ and $V = \Sigma_{:r}^{1/2}\bar{V}_{:r,:}^\top \in \mathbb{R}^{r \times n}$ ($m = 1024, n = 640, r = 128$).
  - `rank_one_magnitude_decomposition(matrix)`: Rank-1 SVD of non-negative magnitude matrices $|U|, |V|$.
- [rotation.py](file:///home/perseuskyogre/Projects/littlebit-gemma/src/littlebit/rotation.py):
  - `compute_joint_itq_rotation(U, V, n_iter=20, seed=None, return_diagnostics=False)`: Forms $X = \begin{bmatrix} U \\ V^\top \end{bmatrix} \in \mathbb{R}^{(m+n)\times r}$, initializes $R \in O(r)$ via QR decomposition with sign-normalized diagonal on an isolated CPU `torch.Generator`, and alternates $B = q(XR)$ and Orthogonal Procrustes SVD ($X^\top B = \tilde{U}\Sigma\tilde{V}^\top \Rightarrow R = \tilde{U}\tilde{V}^\top$) under `torch.no_grad()`.
  - `apply_latent_rotation(U, V, R)`: Returns $U_{\text{rot}} = U R$ and $V_{\text{rot}} = R^\top V$, preserving $U_{\text{rot}} V_{\text{rot}} = U V$ with zero inference-time overhead (folded before scaling and QAT).
- [scaling.py](file:///home/perseuskyogre/Projects/littlebit-gemma/src/littlebit/scaling.py): `initialize_scaling_vectors(U, V)` computes $u_1 \in \mathbb{R}^{m\times 1}$, $u_2 \in \mathbb{R}^{1\times r}$, $v_1 \in \mathbb{R}^{r\times 1}$, $v_2 \in \mathbb{R}^{1\times n}$ from $|U|$ and $|V|$.
- [quantization.py](file:///home/perseuskyogre/Projects/littlebit-gemma/src/littlebit/quantization.py): `binary_quantize(tensor)` validates finite floating-point inputs (hardened in Phase 9.1.1) and maps `< 0 → -1.0`, `>= 0 → +1.0`.
- [ste.py](file:///home/perseuskyogre/Projects/littlebit-gemma/src/littlebit/ste.py): `STEBinary` (identity gradient in `(-1, 1)`, zero outside; used in all experiments) and `SmoothSign` (unused in experiments).
- [forward.py](file:///home/perseuskyogre/Projects/littlebit-gemma/src/littlebit/forward.py) & [layer.py](file:///home/perseuskyogre/Projects/littlebit-gemma/src/littlebit/layer.py): `littlebit_forward` computes:
  $$Y = \Big(\Big(\big((X \odot v_2)\, V_q^\top\big) \odot (v_1^\top \odot u_2)\Big)\, U_q^\top\Big) \odot u_1 = X \widehat{W}^\top$$
  where $\widehat{W} = \operatorname{diag}(u_1) U_q \operatorname{diag}(u_2 \odot v_1^\top) V_q \operatorname{diag}(v_2) \in \mathbb{R}^{m \times n}$.

### Output-Aware QAT Objectives (`scripts/experiment_gemma_qat_output.py`)
1. **`q_proj_mse` (default)**: $\mathcal{L}_{\text{proj}} = \frac{1}{B \cdot 1024}\|Y - \widehat{Y}\|_F^2$ where $Y, \widehat{Y} \in \mathbb{R}^{256 \times 1024}$.
2. **`q_norm_mse` (Phase 9.4)**: Reshapes $\widehat{Y}$ to $(256, 4, 256)$ and applies Gemma 3's **frozen** per-head `Gemma3RMSNorm` ($\epsilon = 10^{-6}$, gain $1 + w_{\text{q\_norm}}$, `requires_grad=False`):
   $$\mathcal{L}_{\text{norm}} = \frac{1}{B \cdot 4 \cdot 256}\big\|\operatorname{q\_norm}(Y_{4\times 256}) - \operatorname{q\_norm}(\widehat{Y}_{4\times 256})\big\|_F^2$$

---

## 3. Experimental Methodology

- **Model**: `google/gemma-3-270m-it`, pinned revision `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3`, BF16, `attn_implementation="eager"`.
- **Hardware & Container**: AMD Radeon RX 9060 XT (16 GB VRAM), Docker image `rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.9.1`, `transformers==4.53.3`, `datasets==3.6.0`.
- **Target Projection & Rank**: `model.layers.0.self_attn.q_proj` (`1024 × 640`, `655,360` parameters = `0.2444%` of `268,098,176`), `rank = 128` (`212,992` binary factor entries + `1,920` scale parameters = `214,912` trainable parameters).
- **Calibration Data (Training/Validation — Disjoint from Test)**: `Salesforce/wikitext` (`wikitext-2-raw-v1`, **`train`** split, commit `b08601e04326c79dfdd32d625aee71d232d685c3`). Documents split by top-level WikiText headings, shuffled with isolated `random.Random(calibration_seed)`, chunked into non-crossing 256-token chunks: `6,144` train tokens (24 chunks) and `2,048` validation tokens (8 chunks) from disjoint documents. Detached FP32 activations captured from the unmodified BF16 model.
- **Training Configuration**: Adam (`lr = 0.001`), `500` steps, minibatch `256` tokens sampled with replacement via isolated CPU `torch.Generator(seed=seed)`.
- **Test Evaluation (Strictly Separate from Calibration)**: `Salesforce/wikitext` (`wikitext-2-raw-v1`, **`test`** split, commit `b08601e04326c79dfdd32d625aee71d232d685c3`, fingerprint `a46124b21ac53738`), sliding window `context_length = 2048`, `stride = 512`, `add_special_tokens=False`, `292,280` scored tokens in BF16.
- **Seeds & Statistics**: Paired seeds `{7, 21, 42, 100, 123}`. All standard deviations are sample SDs (`ddof = 1`).

---

## 4. Phase 8 Findings

- **BF16 Baselines** (`gemma-270m-bf16-wikitext2-ppl.json`, `gemma-270m-bf16-wikitext2-control-ppl.json`): Mean NLL `3.8058843876083133`, Perplexity **`44.9649990216441`** (`70.5–70.9s`, `~4,120–4,147` tok/s, `6,805.92 MiB` peak alloc).
- **Weight-Only vs Output-Aware QAT**:
  - Weight-only STE QAT (`gemma-270m-littlebit-qproj-rank128-wikitext2-ppl.json`): Mean NLL `3.926790`, PPL **`50.743851`** (`+5.778852` over BF16).
  - Five-seed Output-Aware QAT (`q_proj_mse`, seeds `7, 21, 42, 100, 123`): Mean NLL `3.829883 ± 0.008454`, PPL **`46.058463 ± 0.389529`** (`+1.093464` over BF16) — recovering **81.1%** of the PPL degradation caused by weight-only QAT.
- **Calibration Sensitivity (Phase 8.2)**: Holding training seed fixed at `42` and varying `calibration_seed ∈ {42, 101, 202, 303, 404}` yielded PPL **`46.204590 ± 0.074587`** (range `0.191099`) — ~5.2× tighter SD than joint-seed variation (`0.389529`). While calibration-draw variation was substantially smaller than joint-seed variation, the individual contributions of other randomness sources (such as minibatch sampling order or optimization dynamics) cannot be isolated from this experiment alone.
- **Joint-ITQ Under `q_proj_mse` (Phase 8.3C)**: Across all 5 paired seeds, Joint-ITQ (`n_iter = 20`) cut initial validation output MSE by **46.0%** (`375.80 → 203.00`) and final validation MSE by **6.6%** (`42.10 → 39.33`), yet **worsened WikiText-2 PPL in all 5/5 seeds** (`46.450979 ± 0.199488`, paired diff `+0.392517 ± 0.196604`).

---

## 5. Phase 9 Findings

- **Phase 9.1–9.1.1 (Audit & Correctness Fixes, commit `42650f4`)**: Confirmed zero Phase 8 results were affected by library debt; added `torch.isfinite` validation to `binary_quantize`, replaced the tautological forward test with an independent `x @ W_eff.T` reference test, and moved the misplaced `STEBinary` test into `STEBinaryTests` (59 tests passing).
- **Phase 9.2 (Reconstruction–Behaviour Gap Diagnostic, `phase9_2-reconstruction-gap-diagnostics.json`)**: Zero-retraining forward pass on all 10 checkpoints (`2,048`-token non-crossing WikiText-2 test slice, `SHA-256: 5649cc2cc2bc0963...`):
  - At `q_proj`: Joint-ITQ beat Baseline on **5/5 seeds** (`40.583` vs `43.405` MSE, `-6.5%`).
  - Immediately after `q_norm`: Joint-ITQ's advantage collapsed to `-0.4%` (`0.3665` vs `0.3681`), reversing on **3/5 seeds** (`7, 42, 100`) and **3/4 query heads** (Heads 0, 2, 3).
  - 5-seed mean MSE reversed at **`self_attn`** (`10.352` vs `10.181`, `+1.7%`) and reached `+6.1%` worse logit MSE (`2.476` vs `2.335`, 4/5 seeds worse).
- **Phase 9.3 (Attention-Level Analysis, `phase9_3-attention-gap-diagnostics.json`)**: Verified bitwise-exact replay of `Gemma3Attention` (`max_abs_diff = 0.000e+00`) for both the BF16 reference and the seed-42 baseline QAT checkpoint (not independently verified for every checkpoint):
  - Because RoPE is an orthogonal transformation that preserves vector norms and pairwise Euclidean distances, applying the same rotation to teacher and student queries preserves their MSE (`post_rope_q` MSE `0.3680` vs `q_norm` MSE `0.3681`, identical up to BF16 rounding).
  - **First 5-seed mean reversal inside attention occurs at `attn_logits`** (`0.8599` vs `0.8458`, `+1.7%`, driven by Heads 2 & 3: `+7.0%` and `+9.6%` MSE on 4/5 seeds).
  - By `attn_probs` (KL `0.2986` vs `0.2932`) and `value_agg` (`5.961` vs `5.861`), **all 4/4 heads** had worse mean error under Joint-ITQ.
- **Phase 9.4 (Post-`q_norm` QAT Objective, commit `20b5c65`)**: Added `--objective q_norm_mse` with 6 unit tests (65 tests passing) and completed the 5-seed paired runs for both Joint-ITQ (9.4B) and Standard LittleBit (9.4C).

---

## 6. Complete 2×2 Comparison

All values retrieved directly from individual WikiText-2 evaluation JSONs (`experiments/*-wikitext2-ppl.json`, `292,280` tokens, BF16 baseline `44.9649990216441`):

| Seed | Standard `q_proj` | Standard `q_norm` | Joint-ITQ `q_proj` | Joint-ITQ `q_norm` |
|---:|---:|---:|---:|---:|
| **7** | `45.69884884378985` | `45.64669445303702` | `46.24778252457753` | `45.82424069816894` |
| **21** | `46.57359602975511` | `45.26455913269395` | `46.72512990714964` | `46.03672510174435` |
| **42** | `46.23717497728550` | `45.74032925621206` | `46.56318084235014` | `45.74896498073617` |
| **100** | `46.14080084871764` | `46.15458086058601` | `46.44116972536932` | `45.97002782960010` |
| **123** | `45.64189268263806` | `46.48456221010537` | `46.27763348506067` | `45.38328993190419` |
| **Mean ± SD (`ddof=1`)** | **`46.058463 ± 0.389529`** | **`45.858145 ± 0.472019`** | **`46.450979 ± 0.199488`** | **`45.792650 ± 0.255694`** |

### Paired Differences (`ddof = 1`)
- **A. Standard LittleBit (`q_norm − q_proj`)**: `-0.200317 ± 0.786257` PPL (improved in **3/5** seeds).
- **B. Joint-ITQ (`q_norm − q_proj`)**: **`-0.658330 ± 0.206804`** PPL (improved in **5/5** seeds).
- **C. Under `q_proj_mse` (`ITQ − Std`)**: `+0.392517 ± 0.196604` PPL (ITQ improved **0/5** seeds).
- **D. Under `q_norm_mse` (`ITQ − Std`)**: `-0.065496 ± 0.680671` PPL (ITQ improved **2/5** seeds; ~2× lower SD).
- **Descriptive Difference-in-Differences** `(ITQ q_norm − ITQ q_proj) − (Std q_norm − Std q_proj)`: **`-0.458012 ± 0.840733`** (negative in **4/5** seeds; descriptive only, not statistically significant).

---

## 7. Central Observations

- **Measured facts**:
  1. Joint-ITQ cuts initial pre-QAT output MSE by ~46% across all 5 seeds.
  2. Under `q_proj_mse`, Joint-ITQ achieves lower final validation MSE (`39.33` vs `42.10`) yet worse WikiText-2 PPL in **5/5** seeds (`+0.393` PPL).
  3. Switching to `q_norm_mse` improves Joint-ITQ PPL in **5/5** seeds (`-0.658` PPL) and Standard LittleBit in **3/5** seeds (`-0.200` PPL), leaving both approximately tied on mean PPL (`45.793` vs `45.858`) with lower seed variance for Joint-ITQ (`0.256` vs `0.472`).
  4. Both `q_norm_mse` groups have 3–7× higher raw `q_proj` validation MSE (`130.57` ITQ, `293.01` Std) than `q_proj_mse` groups (`39–42`) while achieving lower mean PPL.
- **Interpretation (not proven causation)**: Raw `q_proj` L2 MSE rewards matching radial query norm, which Gemma 3's per-head `q_norm` immediately divides out. Supervising after `q_norm` aligns optimization with the directional/gain-weighted query representation actually consumed by RoPE and `Q K^T`, which may explain why the Joint-ITQ penalty observed under `q_proj_mse` is substantially reduced under `q_norm_mse`.
- **Hypothesis**: Joint-ITQ's rotated initialization may interact differently with scale-invariant `q_norm_mse` gradients than unrotated SVD initialization, potentially contributing to the lower observed seed-to-seed PPL variance under `q_norm_mse`; establishing the exact mechanism would require targeted optimization-trajectory experiments.

---

## 8. Limitations

- **Single projection & single model**: Only `model.layers.0.self_attn.q_proj` (`655,360` params = **~0.244%** of Gemma 3 270M) was quantized; no whole-model compression has been demonstrated.
- **Unpacked FP32 storage**: Checkpoints store unpacked FP32 `U, V` tensors (~`865 KiB`/layer); actual 1-bit bit-packing is not implemented.
- **No custom inference kernels**: Inference uses standard PyTorch BF16 matmuls on dequantized $\pm 1$ tensors; no memory savings or latency speedup has been demonstrated.
- **Small seed count & in-domain calibration**: $n = 5$ paired seeds provide descriptive evidence, not formal statistical significance; calibration used WikiText-2 `train` (in-domain with WikiText-2 `test`). Results cannot be generalized to other models or projections without further study.

---

## 9. Open Questions and Future Directions

- **Research questions**:
  1. Does `q_norm_mse` (and `k_norm_mse` for `k_proj`) generalize across all 18 blocks of Gemma 3 270M, and how do errors compound when compressing an entire transformer block?
  2. How does Rank-128 1-bit + scales — a **theoretical** packed estimate of `~0.372 bpp` assuming FP16/BF16 scales (`30,464` B) or `~0.419 bpp` assuming FP32 scales (`34,304` B), distinct from the current unpacked FP32 implementation (`~10.49 bpp`, `859,648` B) — compare against iso-storage **Rank-9 BF16 SVD** (`~0.366 bpp`, `29,952` B)?
  3. How sensitive are these findings to out-of-domain calibration (e.g., C4) and downstream zero-shot tasks?
- **Engineering extensions**:
  1. Actual `uint8`/`int32` 1-bit weight packing and a 3D-capable, bias-aware `LittleBitLinear` module.
  2. Best-validation-checkpoint selection and cosine LR decay to reduce late-step STE sign-flip variance.

---

## 10. References and Attribution

- **LittleBit** (NeurIPS 2025): B. Lee, D. Kim, Y. You, Y. Kim, *"LittleBit: Ultra Low-Bit Quantization via Latent Factorization"*, https://arxiv.org/abs/2506.13771
- **LittleBit-2** (ICML 2026 / PMLR v306): B. Lee, Y. Kim, *"LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment"*, https://arxiv.org/abs/2603.00042 | https://proceedings.mlr.press/v306/lee26y.html
- **Official Implementation**: Samsung Research, https://github.com/SamsungLabs/LittleBit

All algorithmic inventions (LittleBit, Dual-SVID, Multi-Scale Compensation, LittleBit-2, Joint-ITQ) belong to the original authors. This repository provides an independent educational implementation and single-projection empirical analysis on Gemma 3 270M.
