#!/usr/bin/env python3
"""Phase 9.2 — Zero-retraining diagnostic for the reconstruction-behaviour gap.

Compares unmodified BF16 Gemma 3 270M against the 5 paired Baseline QAT and
Joint-ITQ QAT checkpoints (seeds 7, 21, 42, 100, 123) across intermediate
stages: q_proj -> q_norm -> self_attn -> layer 0 -> layers 5, 11, 17 -> logits.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import re
import statistics
import sys
import time
from pathlib import Path

LOGGER = logging.getLogger("littlebit.diagnose_reconstruction_gap")

MODEL_ID = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "test"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
PROJECTION_PATH = "model.layers.0.self_attn.q_proj"
RANK = 128

SEEDS = (7, 21, 42, 100, 123)
CHUNK_LENGTH = 512
NUM_CHUNKS = 4
TOTAL_TOKENS = CHUNK_LENGTH * NUM_CHUNKS  # 2,048 tokens

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
JSON_OUT = EXPERIMENTS_DIR / "phase9_2-reconstruction-gap-diagnostics.json"
MD_OUT = EXPERIMENTS_DIR / "phase9_2-reconstruction-gap-report.md"
CSV_OUT = EXPERIMENTS_DIR / "phase9_2-reconstruction-gap-metrics.csv"

STAGES = (
    "q_proj",
    "q_norm",
    "self_attn",
    "layer_0",
    "layer_5",
    "layer_11",
    "layer_17",
    "logits",
)


def baseline_checkpoint_path(seed: int) -> Path:
    if seed == 42:
        return EXPERIMENTS_DIR / "gemma-qproj-rank128-output-qat.pt"
    return EXPERIMENTS_DIR / f"gemma-qproj-rank128-output-qat-seed{seed}.pt"


def itq_checkpoint_path(seed: int) -> Path:
    return EXPERIMENTS_DIR / f"gemma-qproj-rank128-output-qat-itq-seed{seed}.pt"


def collect_documents(lines: list[str]) -> list[str]:
    heading_pattern = re.compile(r"^\s*=\s+.+\s+=\s*$")
    documents: list[str] = []
    current_lines: list[str] = []
    for line in lines:
        if heading_pattern.match(line):
            if current_lines:
                documents.append("\n".join(current_lines))
            current_lines = [line]
        elif line:
            current_lines.append(line)
    if current_lines:
        documents.append("\n".join(current_lines))
    return documents


def build_diagnostic_chunks(tokenizer, dataset) -> tuple[list[list[int]], list[dict]]:
    """Select NUM_CHUNKS deterministic CHUNK_LENGTH-token chunks without crossing docs."""
    documents = collect_documents(dataset["text"])
    chunks: list[list[int]] = []
    provenance: list[dict] = []
    for doc_idx, doc_text in enumerate(documents):
        token_ids = tokenizer(doc_text, add_special_tokens=False)["input_ids"]
        for start in range(0, len(token_ids) - CHUNK_LENGTH + 1, CHUNK_LENGTH):
            chunks.append(token_ids[start : start + CHUNK_LENGTH])
            provenance.append(
                {
                    "chunk_index": len(chunks) - 1,
                    "document_index": doc_idx,
                    "doc_token_start": start,
                    "doc_token_end": start + CHUNK_LENGTH,
                }
            )
            if len(chunks) == NUM_CHUNKS:
                return chunks, provenance
    raise RuntimeError(
        f"WikiText-2 test did not yield {NUM_CHUNKS} non-crossing {CHUNK_LENGTH}-token chunks"
    )


def unwrap_tensor(output):
    if isinstance(output, tuple):
        return output[0]
    return output


def load_and_validate_checkpoint(torch, ckpt_path: Path, expected_shapes: dict):
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    metadata = checkpoint.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"Missing or invalid metadata in {ckpt_path}")
    expected_meta = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "projection_path": PROJECTION_PATH,
        "rank": RANK,
    }
    for key, expected_val in expected_meta.items():
        if metadata.get(key) != expected_val:
            raise ValueError(
                f"{ckpt_path}: metadata[{key!r}]={metadata.get(key)!r}, expected {expected_val!r}"
            )
    for name, shape in expected_shapes.items():
        tensor = checkpoint.get(name)
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise ValueError(f"{ckpt_path}: tensor {name!r} has invalid shape")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{ckpt_path}: tensor {name!r} contains non-finite values")
    return checkpoint


def compute_tensor_metrics(torch, ref_chunks: list, cand_chunks: list) -> dict:
    """Compute exact FP64-accumulated MSE, rel Frobenius, cosine, and norm ratio."""
    sq_err = 0.0
    ref_sq = 0.0
    cand_sq = 0.0
    dot = 0.0
    numel = 0
    for ref, cand in zip(ref_chunks, cand_chunks):
        r = ref.to(dtype=torch.float64).reshape(-1)
        c = cand.to(dtype=torch.float64).reshape(-1)
        if not torch.isfinite(r).all() or not torch.isfinite(c).all():
            raise RuntimeError("Non-finite activation detected during metric computation")
        diff = r - c
        sq_err += diff.square().sum().item()
        ref_sq += r.square().sum().item()
        cand_sq += c.square().sum().item()
        dot += torch.dot(r, c).item()
        numel += r.numel()

    ref_norm = math.sqrt(ref_sq)
    cand_norm = math.sqrt(cand_sq)
    return {
        "mse": sq_err / numel,
        "relative_frobenius_error": math.sqrt(sq_err) / ref_norm,
        "cosine_similarity": dot / (ref_norm * cand_norm),
        "norm_ratio": cand_norm / ref_norm,
    }


def compute_per_head_metrics(
    torch, ref_chunks: list, cand_chunks: list, num_heads: int, head_dim: int
) -> list[dict]:
    per_head = []
    for h in range(num_heads):
        h_refs = []
        h_cands = []
        for ref, cand in zip(ref_chunks, cand_chunks):
            if ref.ndim == 3:
                # (B, T, num_heads * head_dim) -> (B, T, num_heads, head_dim)
                r = ref.reshape(*ref.shape[:-1], num_heads, head_dim)[:, :, h, :]
                c = cand.reshape(*cand.shape[:-1], num_heads, head_dim)[:, :, h, :]
            elif ref.ndim == 4:
                # (B, num_heads, T, head_dim) or (B, T, num_heads, head_dim)
                if ref.shape[1] == num_heads and ref.shape[3] == head_dim:
                    r = ref[:, h, :, :]
                    c = cand[:, h, :, :]
                elif ref.shape[2] == num_heads and ref.shape[3] == head_dim:
                    r = ref[:, :, h, :]
                    c = cand[:, :, h, :]
                else:
                    raise ValueError(f"Unexpected 4D head tensor shape: {tuple(ref.shape)}")
            else:
                raise ValueError(f"Unexpected head tensor ndim: {ref.ndim}")
            h_refs.append(r)
            h_cands.append(c)
        m = compute_tensor_metrics(torch, h_refs, h_cands)
        m["head_index"] = h
        per_head.append(m)
    return per_head


def compute_logit_metrics(torch, ref_logits_chunks: list, cand_logits_chunks: list, chunks: list[list[int]]) -> dict:
    """Compute FP32 log-softmax KL(p_BF16 || p_QAT), exact causal NLL, and logit MSE."""
    import torch.nn.functional as F

    kl_sum = 0.0
    kl_positions = 0
    ref_nll_sum = 0.0
    cand_nll_sum = 0.0
    nll_tokens = 0

    for ref_l, cand_l, token_ids in zip(ref_logits_chunks, cand_logits_chunks, chunks):
        # Causal shift: logits[:, :-1, :] predict token_ids[1:]
        r_fp32 = ref_l[:, :-1, :].to(dtype=torch.float32)
        c_fp32 = cand_l[:, :-1, :].to(dtype=torch.float32)
        if not torch.isfinite(r_fp32).all() or not torch.isfinite(c_fp32).all():
            raise RuntimeError("Non-finite logits detected")

        log_p_ref = F.log_softmax(r_fp32, dim=-1)
        log_p_cand = F.log_softmax(c_fp32, dim=-1)
        p_ref = log_p_ref.exp()

        # KL(p_ref || p_cand) = sum p_ref * (log p_ref - log p_cand)
        kl_per_pos = (p_ref * (log_p_ref - log_p_cand)).sum(dim=-1)
        kl_sum += kl_per_pos.double().sum().item()
        kl_positions += kl_per_pos.numel()

        targets = torch.tensor(token_ids[1:], dtype=torch.long).unsqueeze(0)
        ref_nll = F.nll_loss(
            log_p_ref.reshape(-1, log_p_ref.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        ).item()
        cand_nll = F.nll_loss(
            log_p_cand.reshape(-1, log_p_cand.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        ).item()
        ref_nll_sum += ref_nll
        cand_nll_sum += cand_nll
        nll_tokens += targets.numel()

    base_metrics = compute_tensor_metrics(torch, ref_logits_chunks, cand_logits_chunks)
    ref_mean_nll = ref_nll_sum / nll_tokens
    cand_mean_nll = cand_nll_sum / nll_tokens
    base_metrics.update(
        {
            "kl_bf16_to_variant": kl_sum / kl_positions,
            "ref_causal_nll": ref_mean_nll,
            "variant_causal_nll": cand_mean_nll,
            "nll_delta": cand_mean_nll - ref_mean_nll,
            "ref_slice_ppl": math.exp(ref_mean_nll),
            "variant_slice_ppl": math.exp(cand_mean_nll),
            "scored_tokens": nll_tokens,
        }
    )
    return base_metrics


def run_forward_capture(torch, model, chunks: list[list[int]], device) -> tuple[dict[str, list], dict[str, tuple]]:
    """Run all chunks and capture detached CPU tensors at all 8 stages."""
    layer0 = model.model.layers[0]
    attn0 = layer0.self_attn
    hook_targets = {
        "q_proj": attn0.q_proj,
        "q_norm": attn0.q_norm,
        "self_attn": attn0,
        "layer_0": model.model.layers[0],
        "layer_5": model.model.layers[5],
        "layer_11": model.model.layers[11],
        "layer_17": model.model.layers[17],
    }

    captured: dict[str, list] = {stage: [] for stage in STAGES}
    shapes: dict[str, tuple] = {}
    current_step: dict[str, object] = {}

    handles = []
    for name, module in hook_targets.items():
        def make_hook(stage_name):
            def hook(_mod, _inp, out):
                tensor = unwrap_tensor(out)
                if not isinstance(tensor, torch.Tensor):
                    raise RuntimeError(f"Hook {stage_name} did not capture a Tensor")
                current_step[stage_name] = tensor.detach().to(device="cpu").clone()
            return hook
        handles.append(module.register_forward_hook(make_hook(name)))

    try:
        with torch.inference_mode():
            for token_ids in chunks:
                current_step.clear()
                input_ids = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
                outputs = model(input_ids=input_ids, use_cache=False)
                for name in hook_targets:
                    if name not in current_step:
                        raise RuntimeError(f"Hook {name} did not fire")
                    t = current_step[name]
                    captured[name].append(t)
                    shapes[name] = tuple(t.shape)
                logits_cpu = outputs.logits.detach().to(device="cpu").clone()
                captured["logits"].append(logits_cpu)
                shapes["logits"] = tuple(logits_cpu.shape)
    finally:
        for h in handles:
            h.remove()

    return captured, shapes


def summarize_paired(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    sd = statistics.stdev(values) if n > 1 else 0.0
    return {
        "mean": mean,
        "sample_std": sd,
        "min": min(values),
        "max": max(values),
    }


def write_markdown_report(result: dict) -> None:
    cfg = result["configuration"]
    agg = result["five_seed_aggregate"]
    lines = [
        "# Phase 9.2 — Reconstruction–Behaviour Gap Diagnostic Report",
        "",
        "## 1. Experiment Configuration",
        f"- **Model**: `{cfg['model_id']}` @ `{cfg['model_revision']}` (BF16, eager attention)",
        f"- **Target Projection**: `{cfg['projection_path']}` (rank `{cfg['rank']}`, `num_attention_heads={cfg['num_attention_heads']}`, `head_dim={cfg['head_dim']}`)",
        f"- **Diagnostic Slice**: `{cfg['dataset_id']}` (`{cfg['dataset_config']}`, `{cfg['dataset_split']}`, commit `{cfg['dataset_revision']}`, fingerprint `{cfg['dataset_fingerprint']}`)",
        f"- **Slice Structure**: `{cfg['num_chunks']}` chunks × `{cfg['chunk_length']}` tokens = `{cfg['total_tokens']}` tokens (non-crossing document boundaries, `scored_tokens={cfg['scored_tokens']}`, token SHA-256 `{cfg['token_ids_sha256'][:16]}...`)",
        f"- **Runtime**: `{result['runtime']['elapsed_seconds']:.2f}s`, Peak GPU Allocated: `{result['runtime']['peak_allocated_mib']:.2f} MiB`, Reserved: `{result['runtime']['peak_reserved_mib']:.2f} MiB`",
        "",
        "## 2. Five-Seed Aggregate Stage Comparison (`seeds = 7, 21, 42, 100, 123`)",
        "",
        "| Stage | Metric | Baseline Mean ± SD | Joint-ITQ Mean ± SD | Paired Diff (ITQ − Base) | ITQ Better? (Seeds) |",
        "|---|---|---:|---:|---:|---|",
    ]

    for stage in STAGES:
        for metric in ("mse", "relative_frobenius_error", "cosine_similarity", "norm_ratio"):
            s = agg["stages"][stage][metric]
            better_count = s["itq_better_count"]
            lines.append(
                f"| `{stage}` | `{metric}` | `{s['baseline']['mean']:.6g} ± {s['baseline']['sample_std']:.3g}` "
                f"| `{s['itq']['mean']:.6g} ± {s['itq']['sample_std']:.3g}` "
                f"| `{s['paired_diff']['mean']:+.6g} ± {s['paired_diff']['sample_std']:.3g}` "
                f"| {better_count}/5 |"
            )

    for metric in ("kl_bf16_to_variant", "nll_delta", "variant_slice_ppl"):
        s = agg["logits_extra"][metric]
        lines.append(
            f"| `logits` | `{metric}` | `{s['baseline']['mean']:.6g} ± {s['baseline']['sample_std']:.3g}` "
            f"| `{s['itq']['mean']:.6g} ± {s['itq']['sample_std']:.3g}` "
            f"| `{s['paired_diff']['mean']:+.6g} ± {s['paired_diff']['sample_std']:.3g}` "
            f"| {s['itq_better_count']}/5 |"
        )

    lines.extend(
        [
            "",
            "## 3. First Observed Ranking Reversal (MSE)",
            f"- **First stage where Joint-ITQ loses MSE advantage (mean paired diff > 0)**: `{agg['first_mse_reversal_stage']}`",
            f"- **Per-seed first MSE reversal stage**: `{agg['per_seed_first_mse_reversal']}`",
            "",
            "## 4. Per-Head Summary (`q_proj` and `q_norm` MSE, 5-Seed Mean)",
            "",
            "| Stage | Head | Baseline MSE | Joint-ITQ MSE | Paired Diff (ITQ − Base) | ITQ Better (Seeds) |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for stage in ("q_proj", "q_norm"):
        for h_entry in agg["per_head"][stage]:
            lines.append(
                f"| `{stage}` | {h_entry['head_index']} | `{h_entry['baseline']['mean']:.6g}` "
                f"| `{h_entry['itq']['mean']:.6g}` | `{h_entry['paired_diff']['mean']:+.6g}` "
                f"| {h_entry['itq_better_count']}/5 |"
            )

    lines.extend(
        [
            "",
            "## 5. Limitations",
            "- Diagnostic slice is 2,048 tokens (4 × 512) from WikiText-2 test, separate from the full 292,280-token evaluation.",
            "- Five paired seeds establish empirical consistency, not formal statistical significance.",
            "- Single-projection scope (`model.layers.0.self_attn.q_proj`, 0.244% of parameters).",
        ]
    )
    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(result: dict) -> None:
    fieldnames = [
        "seed",
        "variant",
        "stage",
        "mse",
        "relative_frobenius_error",
        "cosine_similarity",
        "norm_ratio",
        "kl_bf16_to_variant",
        "nll_delta",
        "variant_slice_ppl",
    ]
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for seed_str, seed_data in result["per_seed"].items():
            for variant in ("baseline", "itq"):
                for stage in STAGES:
                    m = seed_data[variant]["stages"][stage]
                    row = {
                        "seed": seed_str,
                        "variant": variant,
                        "stage": stage,
                        "mse": m["mse"],
                        "relative_frobenius_error": m["relative_frobenius_error"],
                        "cosine_similarity": m["cosine_similarity"],
                        "norm_ratio": m["norm_ratio"],
                        "kl_bf16_to_variant": m.get("kl_bf16_to_variant", ""),
                        "nll_delta": m.get("nll_delta", ""),
                        "variant_slice_ppl": m.get("variant_slice_ppl", ""),
                    }
                    writer.writerow(row)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    t0 = time.perf_counter()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from experiment_gemma_qat_perplexity import make_littlebit_projection

    if not torch.cuda.is_available():
        LOGGER.error("CUDA/ROCm GPU is required.")
        return 1
    device = torch.device("cuda")

    LOGGER.info("Loading %s @ %s on %s", MODEL_ID, MODEL_REVISION, device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model.to(device)
    model.eval()

    num_heads = model.config.num_attention_heads
    head_dim = model.config.head_dim
    LOGGER.info("Model attention config: num_attention_heads=%d, head_dim=%d", num_heads, head_dim)

    dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=DATASET_SPLIT,
        revision=DATASET_REVISION,
    )
    dataset_fingerprint = getattr(dataset, "_fingerprint", None)
    chunks, chunk_provenance = build_diagnostic_chunks(tokenizer, dataset)
    token_ids_sha256 = hashlib.sha256(
        json.dumps(chunks, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    original_q_proj = model.model.layers[0].self_attn.q_proj
    out_features, in_features = original_q_proj.weight.shape
    expected_shapes = {
        "U": (out_features, RANK),
        "V": (RANK, in_features),
        "u1": (1, out_features),
        "u2": (1, RANK),
        "v1": (RANK, 1),
        "v2": (1, in_features),
    }

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    LOGGER.info("Running BF16 reference forward pass on %d chunks (%d tokens)", NUM_CHUNKS, TOTAL_TOKENS)
    ref_captured, captured_shapes = run_forward_capture(torch, model, chunks, device)
    LOGGER.info("Captured shapes: %s", captured_shapes)

    per_seed: dict[str, dict] = {}
    checkpoints_evaluated = 0

    for seed in SEEDS:
        seed_entry: dict[str, dict] = {}
        for variant, ckpt_path in (
            ("baseline", baseline_checkpoint_path(seed)),
            ("itq", itq_checkpoint_path(seed)),
        ):
            LOGGER.info("Evaluating seed=%d variant=%s (%s)", seed, variant, ckpt_path.name)
            checkpoint = load_and_validate_checkpoint(torch, ckpt_path, expected_shapes)
            replacement = make_littlebit_projection(
                torch,
                checkpoint,
                device,
                original_q_proj.weight.dtype,
                original_q_proj.bias,
            )
            model.model.layers[0].self_attn.q_proj = replacement
            try:
                cand_captured, _ = run_forward_capture(torch, model, chunks, device)
            finally:
                model.model.layers[0].self_attn.q_proj = original_q_proj

            if model.model.layers[0].self_attn.q_proj is not original_q_proj:
                raise RuntimeError("Failed to restore original q_proj")

            stage_metrics: dict[str, dict] = {}
            for stage in STAGES:
                if stage == "logits":
                    stage_metrics[stage] = compute_logit_metrics(
                        torch, ref_captured[stage], cand_captured[stage], chunks
                    )
                else:
                    stage_metrics[stage] = compute_tensor_metrics(
                        torch, ref_captured[stage], cand_captured[stage]
                    )

            per_head_q_proj = compute_per_head_metrics(
                torch, ref_captured["q_proj"], cand_captured["q_proj"], num_heads, head_dim
            )
            per_head_q_norm = compute_per_head_metrics(
                torch, ref_captured["q_norm"], cand_captured["q_norm"], num_heads, head_dim
            )

            seed_entry[variant] = {
                "checkpoint_path": str(ckpt_path.relative_to(REPO_ROOT)),
                "stages": stage_metrics,
                "per_head": {
                    "q_proj": per_head_q_proj,
                    "q_norm": per_head_q_norm,
                },
            }
            checkpoints_evaluated += 1
            del cand_captured

        per_seed[str(seed)] = seed_entry

    torch.cuda.synchronize(device)
    elapsed_seconds = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_res = torch.cuda.max_memory_reserved(device)

    # Aggregate 5-seed paired statistics
    agg_stages: dict[str, dict] = {}
    first_mse_reversal_stage = None
    for stage in STAGES:
        agg_stages[stage] = {}
        for metric in ("mse", "relative_frobenius_error", "cosine_similarity", "norm_ratio"):
            b_vals = [per_seed[str(s)]["baseline"]["stages"][stage][metric] for s in SEEDS]
            i_vals = [per_seed[str(s)]["itq"]["stages"][stage][metric] for s in SEEDS]
            diffs = [i - b for b, i in zip(b_vals, i_vals)]
            if metric in ("mse", "relative_frobenius_error"):
                better = sum(1 for d in diffs if d < 0)
            elif metric == "cosine_similarity":
                better = sum(1 for d in diffs if d > 0)
            else:
                better = sum(1 for b, i in zip(b_vals, i_vals) if abs(i - 1.0) < abs(b - 1.0))
            agg_stages[stage][metric] = {
                "baseline": summarize_paired(b_vals),
                "itq": summarize_paired(i_vals),
                "paired_diff": summarize_paired(diffs),
                "itq_better_count": better,
            }
        if first_mse_reversal_stage is None and agg_stages[stage]["mse"]["paired_diff"]["mean"] > 0:
            first_mse_reversal_stage = stage

    per_seed_first_mse_reversal = {}
    for s in SEEDS:
        rev = None
        for stage in STAGES:
            if (
                per_seed[str(s)]["itq"]["stages"][stage]["mse"]
                > per_seed[str(s)]["baseline"]["stages"][stage]["mse"]
            ):
                rev = stage
                break
        per_seed_first_mse_reversal[str(s)] = rev

    logits_extra: dict[str, dict] = {}
    for metric in ("kl_bf16_to_variant", "nll_delta", "variant_slice_ppl"):
        b_vals = [per_seed[str(s)]["baseline"]["stages"]["logits"][metric] for s in SEEDS]
        i_vals = [per_seed[str(s)]["itq"]["stages"]["logits"][metric] for s in SEEDS]
        diffs = [i - b for b, i in zip(b_vals, i_vals)]
        logits_extra[metric] = {
            "baseline": summarize_paired(b_vals),
            "itq": summarize_paired(i_vals),
            "paired_diff": summarize_paired(diffs),
            "itq_better_count": sum(1 for d in diffs if d < 0),
        }

    agg_per_head: dict[str, list] = {}
    for stage in ("q_proj", "q_norm"):
        head_list = []
        for h in range(num_heads):
            b_vals = [per_seed[str(s)]["baseline"]["per_head"][stage][h]["mse"] for s in SEEDS]
            i_vals = [per_seed[str(s)]["itq"]["per_head"][stage][h]["mse"] for s in SEEDS]
            diffs = [i - b for b, i in zip(b_vals, i_vals)]
            head_list.append(
                {
                    "head_index": h,
                    "baseline": summarize_paired(b_vals),
                    "itq": summarize_paired(i_vals),
                    "paired_diff": summarize_paired(diffs),
                    "itq_better_count": sum(1 for d in diffs if d < 0),
                }
            )
        agg_per_head[stage] = head_list

    result = {
        "configuration": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "dataset_id": DATASET_ID,
            "dataset_config": DATASET_CONFIG,
            "dataset_split": DATASET_SPLIT,
            "dataset_revision": DATASET_REVISION,
            "dataset_fingerprint": dataset_fingerprint,
            "projection_path": PROJECTION_PATH,
            "rank": RANK,
            "num_attention_heads": num_heads,
            "head_dim": head_dim,
            "chunk_length": CHUNK_LENGTH,
            "num_chunks": NUM_CHUNKS,
            "total_tokens": TOTAL_TOKENS,
            "scored_tokens": per_seed[str(SEEDS[0])]["baseline"]["stages"]["logits"]["scored_tokens"],
            "token_ids_sha256": token_ids_sha256,
            "chunk_provenance": chunk_provenance,
            "captured_shapes": {k: list(v) for k, v in captured_shapes.items()},
            "seeds": list(SEEDS),
            "checkpoints_evaluated": checkpoints_evaluated,
        },
        "runtime": {
            "elapsed_seconds": elapsed_seconds,
            "peak_allocated_bytes": peak_alloc,
            "peak_reserved_bytes": peak_res,
            "peak_allocated_mib": peak_alloc / (1024**2),
            "peak_reserved_mib": peak_res / (1024**2),
        },
        "per_seed": per_seed,
        "five_seed_aggregate": {
            "stages": agg_stages,
            "logits_extra": logits_extra,
            "per_head": agg_per_head,
            "first_mse_reversal_stage": first_mse_reversal_stage,
            "per_seed_first_mse_reversal": per_seed_first_mse_reversal,
        },
    }

    JSON_OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(result)
    write_csv(result)

    LOGGER.info("Diagnostic complete in %.2fs (%d checkpoints)", elapsed_seconds, checkpoints_evaluated)
    LOGGER.info("First MSE reversal stage (5-seed mean): %s", first_mse_reversal_stage)
    LOGGER.info("Per-seed first MSE reversal: %s", per_seed_first_mse_reversal)
    LOGGER.info("Wrote %s, %s, %s", JSON_OUT, MD_OUT, CSV_OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
