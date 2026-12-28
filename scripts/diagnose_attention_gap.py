#!/usr/bin/env python3
"""Phase 9.3 — Attention-level behaviour analysis for the reconstruction-behaviour gap.

Inspects internal Gemma 3 Layer 0 self-attention stages across all 5 paired seeds
(7, 21, 42, 100, 123) on the exact Phase 9.2 2,048-token WikiText-2 test slice:
  Stage A: Post-RoPE queries (after q_proj -> q_norm -> apply_rotary_pos_emb)
  Stage B: Pre-softmax attention logits (valid unmasked causal positions only)
  Stage C: Post-softmax attention probabilities (KL, JSD, max abs diff, entropy)
  Stage D: Value aggregation (before o_proj)
  Stage E: Post-o_proj attention output (validated against normal model forward)
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import statistics
import sys
import time
from pathlib import Path

LOGGER = logging.getLogger("littlebit.diagnose_attention_gap")

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
PHASE9_2_JSON = EXPERIMENTS_DIR / "phase9_2-reconstruction-gap-diagnostics.json"

JSON_OUT = EXPERIMENTS_DIR / "phase9_3-attention-gap-diagnostics.json"
MD_OUT = EXPERIMENTS_DIR / "phase9_3-attention-gap-report.md"
CSV_OUT = EXPERIMENTS_DIR / "phase9_3-attention-gap-metrics.csv"

SEEDS = (7, 21, 42, 100, 123)
STAGES = (
    "post_rope_q",
    "attn_logits",
    "attn_probs",
    "value_agg",
    "post_o_proj",
)
EPS = 1e-12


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


def tensor_error_metrics(torch, ref_list: list, cand_list: list, mask_list: list | None = None) -> dict:
    sq_err = 0.0
    ref_sq = 0.0
    cand_sq = 0.0
    dot = 0.0
    abs_err_sum = 0.0
    max_abs_err = 0.0
    numel = 0

    for idx, (ref, cand) in enumerate(zip(ref_list, cand_list)):
        r = ref.to(dtype=torch.float64)
        c = cand.to(dtype=torch.float64)
        if mask_list is not None:
            m = mask_list[idx]
            r = r[m]
            c = c[m]
        else:
            r = r.reshape(-1)
            c = c.reshape(-1)
        if not torch.isfinite(r).all() or not torch.isfinite(c).all():
            raise RuntimeError("Non-finite tensor encountered in error computation")
        diff = r - c
        abs_diff = diff.abs()
        sq_err += diff.square().sum().item()
        ref_sq += r.square().sum().item()
        cand_sq += c.square().sum().item()
        dot += torch.dot(r, c).item()
        abs_err_sum += abs_diff.sum().item()
        cur_max = abs_diff.max().item()
        if cur_max > max_abs_err:
            max_abs_err = cur_max
        numel += r.numel()

    ref_norm = math.sqrt(ref_sq)
    cand_norm = math.sqrt(cand_sq)
    return {
        "mse": sq_err / numel,
        "relative_frobenius_error": math.sqrt(sq_err) / ref_norm,
        "cosine_similarity": dot / (ref_norm * cand_norm),
        "norm_ratio": cand_norm / ref_norm,
        "mean_abs_diff": abs_err_sum / numel,
        "max_abs_diff": max_abs_err,
    }


def prob_divergence_metrics(torch, ref_probs_list: list, cand_probs_list: list) -> dict:
    """Compute FP32 KL(p_ref || p_cand), JSD, max abs diff, and entropy diff."""
    kl_sum = 0.0
    jsd_sum = 0.0
    ref_ent_sum = 0.0
    cand_ent_sum = 0.0
    max_abs_diff = 0.0
    rows = 0

    for ref_p, cand_p in zip(ref_probs_list, cand_probs_list):
        # shape: (1, num_heads, T, T) or (1, T, T) for single head
        p = ref_p.to(dtype=torch.float64).clamp(min=0.0)
        q = cand_p.to(dtype=torch.float64).clamp(min=0.0)
        if not torch.isfinite(p).all() or not torch.isfinite(q).all():
            raise RuntimeError("Non-finite attention probabilities detected")

        cur_max = (p - q).abs().max().item()
        if cur_max > max_abs_diff:
            max_abs_diff = cur_max

        # Safe log terms: 0 * log(0) = 0; clamp denominator to EPS
        p_safe = p.clamp(min=EPS)
        q_safe = q.clamp(min=EPS)
        m_safe = (0.5 * (p + q)).clamp(min=EPS)

        kl_pq = torch.where(p > 0, p * (p_safe.log() - q_safe.log()), torch.zeros_like(p)).sum(dim=-1)
        kl_pm = torch.where(p > 0, p * (p_safe.log() - m_safe.log()), torch.zeros_like(p)).sum(dim=-1)
        kl_qm = torch.where(q > 0, q * (q_safe.log() - m_safe.log()), torch.zeros_like(q)).sum(dim=-1)
        jsd = 0.5 * (kl_pm + kl_qm)

        ent_p = -torch.where(p > 0, p * p_safe.log(), torch.zeros_like(p)).sum(dim=-1)
        ent_q = -torch.where(q > 0, q * q_safe.log(), torch.zeros_like(q)).sum(dim=-1)

        kl_sum += kl_pq.sum().item()
        jsd_sum += jsd.sum().item()
        ref_ent_sum += ent_p.sum().item()
        cand_ent_sum += ent_q.sum().item()
        rows += kl_pq.numel()

    ref_ent = ref_ent_sum / rows
    cand_ent = cand_ent_sum / rows
    return {
        "kl_bf16_to_variant": kl_sum / rows,
        "jsd": jsd_sum / rows,
        "max_abs_prob_diff": max_abs_diff,
        "ref_entropy": ref_ent,
        "variant_entropy": cand_ent,
        "entropy_diff": cand_ent - ref_ent,
    }


def run_diagnostic_attention(torch, attn_mod, q_proj_module, captured_inputs: list[dict], apply_rotary_pos_emb, repeat_kv):
    """Replay exact Gemma3Attention.forward operations and return all 5 internal stages."""
    import torch.nn.functional as F

    out = {stage: [] for stage in STAGES}
    valid_masks = []
    shapes = {}

    with torch.inference_mode():
        for inp in captured_inputs:
            hidden_states = inp["hidden_states"]
            position_embeddings = inp["position_embeddings"]
            attention_mask = inp["attention_mask"]

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, attn_mod.head_dim)

            query_states = q_proj_module(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = attn_mod.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            value_states = attn_mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            query_states = attn_mod.q_norm(query_states)
            key_states = attn_mod.k_norm(key_states)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            # Stage A: Post-RoPE queries (1, num_heads, T, head_dim)
            out["post_rope_q"].append(query_states.detach().cpu())
            shapes["post_rope_q"] = tuple(query_states.shape)

            key_states = repeat_kv(key_states, attn_mod.num_key_value_groups)
            value_states = repeat_kv(value_states, attn_mod.num_key_value_groups)

            # Stage B: Attention logits (pre-softmax)
            raw_logits = torch.matmul(query_states, key_states.transpose(2, 3)) * attn_mod.scaling
            if attention_mask is not None:
                causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
                masked_logits = raw_logits + causal_mask
                # Valid positions are where causal_mask == 0
                valid_mask = (causal_mask == 0).expand_as(raw_logits).detach().cpu()
            else:
                masked_logits = raw_logits
                valid_mask = torch.ones_like(raw_logits, dtype=torch.bool).detach().cpu()
            out["attn_logits"].append(raw_logits.detach().cpu())
            valid_masks.append(valid_mask)
            shapes["attn_logits"] = tuple(raw_logits.shape)

            # Stage C: Attention probabilities (upcast to fp32 softmax, cast back to query.dtype)
            attn_probs = F.softmax(masked_logits, dim=-1, dtype=torch.float32).to(query_states.dtype)
            out["attn_probs"].append(attn_probs.detach().cpu())
            shapes["attn_probs"] = tuple(attn_probs.shape)

            # Stage D: Value aggregation before o_proj -> (1, T, num_heads, head_dim)
            value_agg = torch.matmul(attn_probs, value_states).transpose(1, 2).contiguous()
            out["value_agg"].append(value_agg.detach().cpu())
            shapes["value_agg"] = tuple(value_agg.shape)

            # Stage E: Post-o_proj attention output -> (1, T, hidden_size)
            post_o = attn_mod.o_proj(value_agg.reshape(*input_shape, -1).contiguous())
            out["post_o_proj"].append(post_o.detach().cpu())
            shapes["post_o_proj"] = tuple(post_o.shape)

    return out, valid_masks, shapes


def write_markdown_report(result: dict) -> None:
    cfg = result["configuration"]
    val = result["numerical_validation"]
    agg = result["five_seed_aggregate"]

    lines = [
        "# Phase 9.3 — Attention-Level Behaviour Analysis Report",
        "",
        "## 1. Gemma 3 Attention Implementation & Instrumentation",
        "- **Inspected Source**: `transformers.models.gemma3.modeling_gemma3.Gemma3Attention.forward` and `eager_attention_forward` (`transformers==4.53.3`).",
        "- **Exact Execution Order**: `q_proj/k_proj/v_proj` → `view/transpose(1,2)` → `q_norm/k_norm` (per-head RMSNorm) → `apply_rotary_pos_emb` (**Stage A**) → `repeat_kv` → `matmul(Q, K^T) * self.scaling` (**Stage B**) → `+ causal_mask` → `fp32 softmax -> bf16` (**Stage C**) → `matmul(P, V).transpose(1,2)` (**Stage D**) → `o_proj` (**Stage E**).",
        f"- **Model**: `{cfg['model_id']}` @ `{cfg['model_revision']}` (`num_heads={cfg['num_attention_heads']}`, `num_kv_heads={cfg['num_key_value_heads']}`, `head_dim={cfg['head_dim']}`, `scaling={cfg['scaling']}`).",
        f"- **Token Slice**: Exact Phase 9.2 slice (`{cfg['num_chunks']}×{cfg['chunk_length']}={cfg['total_tokens']}` tokens, SHA-256 `{cfg['token_ids_sha256']}`, matches Phase 9.2: `{cfg['matches_phase9_2_token_hash']}`).",
        f"- **Numerical Validation (Normal vs Diagnostic `post_o_proj`)**: BF16 max abs diff = `{val['bf16_max_abs_diff']:.3e}`, Seed-42 Baseline max abs diff = `{val['seed42_baseline_max_abs_diff']:.3e}`.",
        f"- **Runtime**: `{result['runtime']['elapsed_seconds']:.2f}s`, Peak GPU Allocated: `{result['runtime']['peak_allocated_mib']:.2f} MiB`, Reserved: `{result['runtime']['peak_reserved_mib']:.2f} MiB`.",
        "",
        "## 2. Five-Seed Aggregate Stage Comparison (`seeds = 7, 21, 42, 100, 123`)",
        "",
        "| Stage | Metric | Baseline Mean ± SD | Joint-ITQ Mean ± SD | Paired Diff (ITQ − Base) | ITQ Better (Seeds) |",
        "|---|---|---:|---:|---:|---|",
    ]

    for stage in ("post_rope_q", "attn_logits", "value_agg", "post_o_proj"):
        for metric in ("mse", "relative_frobenius_error", "cosine_similarity", "norm_ratio"):
            s = agg["stages"][stage][metric]
            lines.append(
                f"| `{stage}` | `{metric}` | `{s['baseline']['mean']:.6g} ± {s['baseline']['sample_std']:.3g}` "
                f"| `{s['itq']['mean']:.6g} ± {s['itq']['sample_std']:.3g}` "
                f"| `{s['paired_diff']['mean']:+.6g} ± {s['paired_diff']['sample_std']:.3g}` "
                f"| {s['itq_better_count']}/5 |"
            )

    for metric in ("kl_bf16_to_variant", "jsd", "max_abs_prob_diff", "entropy_diff"):
        s = agg["stages"]["attn_probs"][metric]
        lines.append(
            f"| `attn_probs` | `{metric}` | `{s['baseline']['mean']:.6g} ± {s['baseline']['sample_std']:.3g}` "
            f"| `{s['itq']['mean']:.6g} ± {s['itq']['sample_std']:.3g}` "
            f"| `{s['paired_diff']['mean']:+.6g} ± {s['paired_diff']['sample_std']:.3g}` "
            f"| {s['itq_better_count']}/5 |"
        )

    lines.extend(
        [
            "",
            "## 3. First Observed Ranking Reversal Within Attention",
            f"- **First stage where 5-seed mean primary error reverses (ITQ worse than Baseline)**: `{agg['first_reversal_stage']}`",
            f"- **Per-seed first reversal stage**: `{agg['per_seed_first_reversal']}`",
            "",
            "## 4. Per-Head Summary (5-Seed Mean)",
            "",
            "| Stage | Head | Primary Metric | Baseline Mean | Joint-ITQ Mean | Paired Diff (ITQ − Base) | ITQ Better (Seeds) |",
            "|---|---:|---|---:|---:|---:|---|",
        ]
    )
    for stage, metric_name in (
        ("post_rope_q", "mse"),
        ("attn_logits", "mse"),
        ("attn_probs", "kl_bf16_to_variant"),
        ("value_agg", "mse"),
    ):
        for h_entry in agg["per_head"][stage]:
            lines.append(
                f"| `{stage}` | {h_entry['head_index']} | `{metric_name}` "
                f"| `{h_entry['baseline']['mean']:.6g}` | `{h_entry['itq']['mean']:.6g}` "
                f"| `{h_entry['paired_diff']['mean']:+.6g}` | {h_entry['itq_better_count']}/5 |"
            )

    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(result: dict) -> None:
    fieldnames = [
        "seed", "variant", "stage", "mse", "relative_frobenius_error",
        "cosine_similarity", "norm_ratio", "mean_abs_diff", "max_abs_diff",
        "kl_bf16_to_variant", "jsd", "max_abs_prob_diff", "entropy_diff",
    ]
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for seed_str, seed_data in result["per_seed"].items():
            for variant in ("baseline", "itq"):
                for stage in STAGES:
                    m = seed_data[variant]["stages"][stage]
                    row = {"seed": seed_str, "variant": variant, "stage": stage}
                    for k in fieldnames[3:]:
                        row[k] = m.get(k, "")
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
    from transformers.models.gemma3.modeling_gemma3 import (
        apply_rotary_pos_emb,
        repeat_kv,
    )

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from diagnose_reconstruction_gap import (
        DATASET_CONFIG,
        DATASET_ID,
        DATASET_REVISION,
        DATASET_SPLIT,
        MODEL_ID,
        MODEL_REVISION,
        PROJECTION_PATH,
        RANK,
        baseline_checkpoint_path,
        build_diagnostic_chunks,
        itq_checkpoint_path,
        load_and_validate_checkpoint,
    )
    from experiment_gemma_qat_perplexity import make_littlebit_projection

    phase9_2 = json.loads(PHASE9_2_JSON.read_text(encoding="utf-8"))
    expected_token_hash = phase9_2["configuration"]["token_ids_sha256"]

    if not torch.cuda.is_available():
        LOGGER.error("CUDA/ROCm GPU is required.")
        return 1
    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model.to(device)
    model.eval()

    dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT, revision=DATASET_REVISION)
    chunks, _ = build_diagnostic_chunks(tokenizer, dataset)
    token_ids_sha256 = hashlib.sha256(
        json.dumps(chunks, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if token_ids_sha256 != expected_token_hash:
        raise RuntimeError(
            f"Token slice hash mismatch: {token_ids_sha256} != Phase 9.2 {expected_token_hash}"
        )
    LOGGER.info("Verified exact Phase 9.2 token slice SHA-256: %s", token_ids_sha256)

    attn0 = model.model.layers[0].self_attn
    original_q_proj = attn0.q_proj
    num_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.head_dim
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

    # Capture exact inputs and normal outputs of layers.0.self_attn on BF16
    captured_inputs = []
    normal_bf16_outputs = []

    def pre_hook(_mod, args, kwargs):
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        pe = kwargs["position_embeddings"] if "position_embeddings" in kwargs else args[1]
        am = kwargs.get("attention_mask", args[2] if len(args) > 2 else None)
        captured_inputs.append(
            {
                "hidden_states": hs.detach().clone(),
                "position_embeddings": (pe[0].detach().clone(), pe[1].detach().clone()),
                "attention_mask": None if am is None else am.detach().clone(),
            }
        )

    def post_hook(_mod, _inp, out):
        normal_bf16_outputs.append(out[0].detach().cpu().clone())

    h_pre = attn0.register_forward_pre_hook(pre_hook, with_kwargs=True)
    h_post = attn0.register_forward_hook(post_hook)
    try:
        with torch.inference_mode():
            for token_ids in chunks:
                input_ids = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
                model(input_ids=input_ids, use_cache=False)
    finally:
        h_pre.remove()
        h_post.remove()

    ref_stages, valid_masks, stage_shapes = run_diagnostic_attention(
        torch, attn0, original_q_proj, captured_inputs, apply_rotary_pos_emb, repeat_kv
    )

    bf16_max_abs_diff = max(
        (n.float() - d.float()).abs().max().item()
        for n, d in zip(normal_bf16_outputs, ref_stages["post_o_proj"])
    )
    LOGGER.info("Numerical validation (BF16 normal vs diagnostic post_o_proj): max_abs_diff=%.3e", bf16_max_abs_diff)

    # Also validate one QAT checkpoint (seed 42 baseline) against normal model forward
    seed42_ckpt = load_and_validate_checkpoint(torch, baseline_checkpoint_path(42), expected_shapes)
    seed42_q_proj = make_littlebit_projection(
        torch, seed42_ckpt, device, original_q_proj.weight.dtype, original_q_proj.bias
    )
    normal_s42_outputs = []
    attn0.q_proj = seed42_q_proj
    h_post2 = attn0.register_forward_hook(lambda _m, _i, o: normal_s42_outputs.append(o[0].detach().cpu().clone()))
    try:
        with torch.inference_mode():
            for token_ids in chunks:
                input_ids = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
                model(input_ids=input_ids, use_cache=False)
    finally:
        h_post2.remove()
        attn0.q_proj = original_q_proj

    diag_s42_stages, _, _ = run_diagnostic_attention(
        torch, attn0, seed42_q_proj, captured_inputs, apply_rotary_pos_emb, repeat_kv
    )
    seed42_max_abs_diff = max(
        (n.float() - d.float()).abs().max().item()
        for n, d in zip(normal_s42_outputs, diag_s42_stages["post_o_proj"])
    )
    LOGGER.info("Numerical validation (seed-42 baseline normal vs diagnostic): max_abs_diff=%.3e", seed42_max_abs_diff)

    per_seed: dict[str, dict] = {}
    checkpoints_evaluated = 0

    for seed in SEEDS:
        seed_entry = {}
        for variant, ckpt_path in (
            ("baseline", baseline_checkpoint_path(seed)),
            ("itq", itq_checkpoint_path(seed)),
        ):
            ckpt = load_and_validate_checkpoint(torch, ckpt_path, expected_shapes)
            q_proj_rep = make_littlebit_projection(
                torch, ckpt, device, original_q_proj.weight.dtype, original_q_proj.bias
            )
            cand_stages, _, _ = run_diagnostic_attention(
                torch, attn0, q_proj_rep, captured_inputs, apply_rotary_pos_emb, repeat_kv
            )

            stage_metrics = {
                "post_rope_q": tensor_error_metrics(torch, ref_stages["post_rope_q"], cand_stages["post_rope_q"]),
                "attn_logits": tensor_error_metrics(torch, ref_stages["attn_logits"], cand_stages["attn_logits"], valid_masks),
                "attn_probs": prob_divergence_metrics(torch, ref_stages["attn_probs"], cand_stages["attn_probs"]),
                "value_agg": tensor_error_metrics(torch, ref_stages["value_agg"], cand_stages["value_agg"]),
                "post_o_proj": tensor_error_metrics(torch, ref_stages["post_o_proj"], cand_stages["post_o_proj"]),
            }

            per_head = {"post_rope_q": [], "attn_logits": [], "attn_probs": [], "value_agg": []}
            for h in range(num_heads):
                # post_rope_q: (1, H, T, D)
                m_q = tensor_error_metrics(
                    torch,
                    [t[:, h, :, :] for t in ref_stages["post_rope_q"]],
                    [t[:, h, :, :] for t in cand_stages["post_rope_q"]],
                )
                m_q["head_index"] = h
                per_head["post_rope_q"].append(m_q)

                # attn_logits: (1, H, T, T)
                m_l = tensor_error_metrics(
                    torch,
                    [t[:, h, :, :] for t in ref_stages["attn_logits"]],
                    [t[:, h, :, :] for t in cand_stages["attn_logits"]],
                    [m[:, h, :, :] for m in valid_masks],
                )
                m_l["head_index"] = h
                per_head["attn_logits"].append(m_l)

                # attn_probs: (1, H, T, T)
                m_p = prob_divergence_metrics(
                    torch,
                    [t[:, h, :, :] for t in ref_stages["attn_probs"]],
                    [t[:, h, :, :] for t in cand_stages["attn_probs"]],
                )
                m_p["head_index"] = h
                per_head["attn_probs"].append(m_p)

                # value_agg: (1, T, H, D)
                m_v = tensor_error_metrics(
                    torch,
                    [t[:, :, h, :] for t in ref_stages["value_agg"]],
                    [t[:, :, h, :] for t in cand_stages["value_agg"]],
                )
                m_v["head_index"] = h
                per_head["value_agg"].append(m_v)

            seed_entry[variant] = {
                "checkpoint_path": str(ckpt_path.relative_to(REPO_ROOT)),
                "stages": stage_metrics,
                "per_head": per_head,
            }
            checkpoints_evaluated += 1
            del cand_stages
        per_seed[str(seed)] = seed_entry

    torch.cuda.synchronize(device)
    elapsed_seconds = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_res = torch.cuda.max_memory_reserved(device)

    agg_stages: dict[str, dict] = {}
    for stage in ("post_rope_q", "attn_logits", "value_agg", "post_o_proj"):
        agg_stages[stage] = {}
        for metric in ("mse", "relative_frobenius_error", "cosine_similarity", "norm_ratio", "mean_abs_diff", "max_abs_diff"):
            b_vals = [per_seed[str(s)]["baseline"]["stages"][stage][metric] for s in SEEDS]
            i_vals = [per_seed[str(s)]["itq"]["stages"][stage][metric] for s in SEEDS]
            diffs = [i - b for b, i in zip(b_vals, i_vals)]
            if metric == "cosine_similarity":
                better = sum(1 for d in diffs if d > 0)
            elif metric == "norm_ratio":
                better = sum(1 for b, i in zip(b_vals, i_vals) if abs(i - 1.0) < abs(b - 1.0))
            else:
                better = sum(1 for d in diffs if d < 0)
            agg_stages[stage][metric] = {
                "baseline": summarize_paired(b_vals),
                "itq": summarize_paired(i_vals),
                "paired_diff": summarize_paired(diffs),
                "itq_better_count": better,
            }

    agg_stages["attn_probs"] = {}
    for metric in ("kl_bf16_to_variant", "jsd", "max_abs_prob_diff", "entropy_diff"):
        b_vals = [per_seed[str(s)]["baseline"]["stages"]["attn_probs"][metric] for s in SEEDS]
        i_vals = [per_seed[str(s)]["itq"]["stages"]["attn_probs"][metric] for s in SEEDS]
        diffs = [i - b for b, i in zip(b_vals, i_vals)]
        if metric == "entropy_diff":
            better = sum(1 for b, i in zip(b_vals, i_vals) if abs(i) < abs(b))
        else:
            better = sum(1 for d in diffs if d < 0)
        agg_stages["attn_probs"][metric] = {
            "baseline": summarize_paired(b_vals),
            "itq": summarize_paired(i_vals),
            "paired_diff": summarize_paired(diffs),
            "itq_better_count": better,
        }

    primary_metric = {
        "post_rope_q": "mse",
        "attn_logits": "mse",
        "attn_probs": "kl_bf16_to_variant",
        "value_agg": "mse",
        "post_o_proj": "mse",
    }
    first_reversal_stage = None
    for stage in STAGES:
        if agg_stages[stage][primary_metric[stage]]["paired_diff"]["mean"] > 0:
            first_reversal_stage = stage
            break

    per_seed_first_reversal = {}
    for s in SEEDS:
        rev = None
        for stage in STAGES:
            pm = primary_metric[stage]
            if per_seed[str(s)]["itq"]["stages"][stage][pm] > per_seed[str(s)]["baseline"]["stages"][stage][pm]:
                rev = stage
                break
        per_seed_first_reversal[str(s)] = rev

    agg_per_head = {}
    for stage, pm in (("post_rope_q", "mse"), ("attn_logits", "mse"), ("attn_probs", "kl_bf16_to_variant"), ("value_agg", "mse")):
        h_list = []
        for h in range(num_heads):
            b_vals = [per_seed[str(s)]["baseline"]["per_head"][stage][h][pm] for s in SEEDS]
            i_vals = [per_seed[str(s)]["itq"]["per_head"][stage][h][pm] for s in SEEDS]
            diffs = [i - b for b, i in zip(b_vals, i_vals)]
            h_list.append(
                {
                    "head_index": h,
                    "baseline": summarize_paired(b_vals),
                    "itq": summarize_paired(i_vals),
                    "paired_diff": summarize_paired(diffs),
                    "itq_better_count": sum(1 for d in diffs if d < 0),
                }
            )
        agg_per_head[stage] = h_list

    result = {
        "configuration": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "dataset_id": DATASET_ID,
            "dataset_config": DATASET_CONFIG,
            "dataset_split": DATASET_SPLIT,
            "dataset_revision": DATASET_REVISION,
            "projection_path": PROJECTION_PATH,
            "rank": RANK,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "scaling": float(attn0.scaling),
            "num_chunks": len(chunks),
            "chunk_length": len(chunks[0]),
            "total_tokens": sum(len(c) for c in chunks),
            "token_ids_sha256": token_ids_sha256,
            "matches_phase9_2_token_hash": token_ids_sha256 == expected_token_hash,
            "stage_shapes": {k: list(v) for k, v in stage_shapes.items()},
            "checkpoints_evaluated": checkpoints_evaluated,
        },
        "numerical_validation": {
            "bf16_max_abs_diff": bf16_max_abs_diff,
            "seed42_baseline_max_abs_diff": seed42_max_abs_diff,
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
            "per_head": agg_per_head,
            "first_reversal_stage": first_reversal_stage,
            "per_seed_first_reversal": per_seed_first_reversal,
        },
    }

    JSON_OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(result)
    write_csv(result)

    LOGGER.info("Phase 9.3 complete in %.2fs (%d checkpoints)", elapsed_seconds, checkpoints_evaluated)
    LOGGER.info("First reversal stage (5-seed mean): %s", first_reversal_stage)
    LOGGER.info("Per-seed first reversal: %s", per_seed_first_reversal)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
