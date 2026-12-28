#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import random
import re
import sys
import argparse
from pathlib import Path

LOGGER = logging.getLogger("littlebit.experiment_gemma_qat_output")

MODEL_ID = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "train"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
PROJECTION_PATH = "model.layers.0.self_attn.q_proj"
RANK = 128
SEED = 42
CHUNK_LENGTH = 256
CALIBRATION_TOKENS = 8192
VALIDATION_TOKENS = 2048
TRAINING_TOKENS = CALIBRATION_TOKENS - VALIDATION_TOKENS
MINIBATCH_TOKENS = 256
LEARNING_RATE = 0.001
OPTIMIZATION_STEPS = 500
CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-qproj-rank128-output-qat.pt"
)
RESULT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gemma-qproj-rank128-output-qat.json"
)


def collect_documents(lines):
    heading_pattern = re.compile(r"^\s*=\s+.+\s+=\s*$")
    documents = []
    current_lines = []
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


def apply_post_qnorm(prediction, q_norm, num_heads: int, head_dim: int):
    if prediction.shape[-1] != num_heads * head_dim:
        raise ValueError(
            f"prediction last dim {prediction.shape[-1]} != num_heads * head_dim ({num_heads * head_dim})"
        )
    reshaped = prediction.reshape(*prediction.shape[:-1], num_heads, head_dim)
    return q_norm(reshaped)


def collect_calibration_data(
    torch,
    tokenizer,
    model,
    dataset,
    device,
    seed,
    capture_qnorm: bool = False,
):
    attn0 = model.model.layers[0].self_attn
    projection = attn0.q_proj
    q_norm = attn0.q_norm
    hidden_chunks = []
    target_chunks = []
    qnorm_target_chunks = []
    captured_hidden = []
    captured_targets = []
    captured_qnorm_targets = []

    def capture_input(_module, inputs):
        captured_hidden.append(
            inputs[0].detach().to(device="cpu", dtype=torch.float32).clone()
        )

    def capture_output(_module, _inputs, output):
        captured_targets.append(
            output.detach().to(device="cpu", dtype=torch.float32).clone()
        )

    def capture_qnorm_output(_module, _inputs, output):
        # q_norm output in Gemma3Attention has shape (B, num_heads, T, head_dim)
        # transpose to (B, T, num_heads, head_dim) then flatten batch*T
        t = output.detach().to(device="cpu", dtype=torch.float32).clone()
        if t.ndim != 4:
            raise RuntimeError(f"Expected 4D q_norm output, got shape {tuple(t.shape)}")
        t = t.transpose(1, 2).contiguous().reshape(-1, t.shape[1], t.shape[3])
        captured_qnorm_targets.append(t)

    documents = collect_documents(dataset["text"])
    document_order = select_document_order(len(documents), seed)
    train_chunks_needed = TRAINING_TOKENS // CHUNK_LENGTH
    validation_chunks_needed = VALIDATION_TOKENS // CHUNK_LENGTH
    train_chunks = 0
    validation_chunks = 0

    pre_hook = projection.register_forward_pre_hook(capture_input)
    post_hook = projection.register_forward_hook(capture_output)
    qnorm_hook = q_norm.register_forward_hook(capture_qnorm_output) if capture_qnorm else None
    try:
        with torch.no_grad():
            for document_index in document_order:
                token_ids = tokenizer(
                    documents[document_index],
                    add_special_tokens=False,
                )["input_ids"]
                document_chunks = [
                    token_ids[start : start + CHUNK_LENGTH]
                    for start in range(0, len(token_ids) - CHUNK_LENGTH + 1, CHUNK_LENGTH)
                ]
                if not document_chunks:
                    continue

                if train_chunks < train_chunks_needed:
                    destination = "train"
                    chunks_needed = train_chunks_needed - train_chunks
                elif validation_chunks < validation_chunks_needed:
                    destination = "validation"
                    chunks_needed = validation_chunks_needed - validation_chunks
                else:
                    break

                for token_chunk in document_chunks[:chunks_needed]:
                    input_ids = torch.tensor(
                        token_chunk,
                        dtype=torch.long,
                        device=device,
                    ).unsqueeze(0)
                    captured_hidden.clear()
                    captured_targets.clear()
                    captured_qnorm_targets.clear()
                    model(input_ids=input_ids)
                    if len(captured_hidden) != 1 or len(captured_targets) != 1:
                        raise RuntimeError(
                            "Expected one q_proj input and output capture per chunk"
                        )
                    hidden = captured_hidden[0].reshape(-1, captured_hidden[0].shape[-1])
                    target = captured_targets[0].reshape(-1, captured_targets[0].shape[-1])
                    if hidden.shape[0] != CHUNK_LENGTH or target.shape[0] != CHUNK_LENGTH:
                        raise RuntimeError("Captured q_proj chunk has an unexpected length")
                    if capture_qnorm:
                        if len(captured_qnorm_targets) != 1 or captured_qnorm_targets[0].shape[0] != CHUNK_LENGTH:
                            raise RuntimeError("Captured q_norm chunk has an unexpected length")
                        qnorm_target_chunks.append(captured_qnorm_targets[0])
                    if destination == "train":
                        hidden_chunks.append(hidden)
                        target_chunks.append(target)
                        train_chunks += 1
                    else:
                        hidden_chunks.append(hidden)
                        target_chunks.append(target)
                        validation_chunks += 1
                    if (
                        train_chunks == train_chunks_needed
                        and validation_chunks == validation_chunks_needed
                    ):
                        break
                if (
                    train_chunks == train_chunks_needed
                    and validation_chunks == validation_chunks_needed
                ):
                    break
    finally:
        pre_hook.remove()
        post_hook.remove()
        if qnorm_hook is not None:
            qnorm_hook.remove()

    if train_chunks != train_chunks_needed or validation_chunks != validation_chunks_needed:
        raise RuntimeError(
            "WikiText train split did not provide enough independent 256-token "
            "chunks for the requested calibration split"
        )

    hidden_data = torch.cat(hidden_chunks, dim=0)
    target_data = torch.cat(target_chunks, dim=0)
    train_end = TRAINING_TOKENS
    if capture_qnorm:
        qnorm_data = torch.cat(qnorm_target_chunks, dim=0)
        return (
            hidden_data[:train_end],
            target_data[:train_end],
            hidden_data[train_end:],
            target_data[train_end:],
            qnorm_data[:train_end],
            qnorm_data[train_end:],
        )
    return (
        hidden_data[:train_end],
        target_data[:train_end],
        hidden_data[train_end:],
        target_data[train_end:],
    )


def select_document_order(num_documents: int, calibration_seed: int) -> list[int]:
    document_order = list(range(num_documents))
    random.Random(calibration_seed).shuffle(document_order)
    return document_order


def sample_minibatch_indices(
    torch,
    num_tokens: int,
    minibatch_tokens: int,
    rng,
):
    return torch.randint(
        num_tokens,
        (minibatch_tokens,),
        generator=rng,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--calibration-seed",
        type=int,
        default=None,
        help="Seed for calibration document shuffling and sample selection (defaults to --seed).",
    )
    parser.add_argument(
        "--dataset-revision",
        default=DATASET_REVISION,
        help="Dataset branch, tag, or commit.",
    )
    parser.add_argument(
        "--use-itq",
        action="store_true",
        help="Apply LittleBit-2 Joint-ITQ latent rotation after SVD and before scaling.",
    )
    parser.add_argument(
        "--itq-iters",
        type=int,
        default=20,
        help="Number of Joint-ITQ alternating iterations when --use-itq is enabled.",
    )
    parser.add_argument(
        "--itq-seed",
        type=int,
        default=None,
        help="Seed for Joint-ITQ orthogonal initialization (defaults to --seed).",
    )
    parser.add_argument(
        "--objective",
        choices=("q_proj_mse", "q_norm_mse"),
        default="q_proj_mse",
        help="Reconstruction objective: raw q_proj MSE (default) or post-q_norm MSE.",
    )
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--result-path", type=Path, default=RESULT_PATH)
    args = parser.parse_args(argv)
    if args.calibration_seed is None:
        args.calibration_seed = args.seed
    if args.itq_seed is None:
        args.itq_seed = args.seed
    return args


def evaluate_output_error(
    torch,
    hidden_data,
    target_data,
    parameters,
    device,
    bias=None,
    q_norm=None,
    num_heads: int | None = None,
    head_dim: int | None = None,
):
    U, V, u1, u2, v1, v2 = parameters
    from littlebit.forward import littlebit_forward
    from littlebit.ste import STEBinary

    squared_error_sum = torch.zeros((), dtype=torch.float64, device=device)
    target_squared_sum = torch.zeros((), dtype=torch.float64, device=device)
    pred_squared_sum = torch.zeros((), dtype=torch.float64, device=device)
    element_count = 0
    with torch.no_grad():
        for start in range(0, hidden_data.shape[0], MINIBATCH_TOKENS):
            end = min(start + MINIBATCH_TOKENS, hidden_data.shape[0])
            hidden = hidden_data[start:end].to(device=device)
            target = target_data[start:end].to(device=device)
            prediction = littlebit_forward(
                hidden,
                STEBinary.apply(U),
                STEBinary.apply(V),
                u1,
                u2,
                v1,
                v2,
            )
            if bias is not None:
                prediction = prediction + bias
            if q_norm is not None:
                prediction = apply_post_qnorm(prediction, q_norm, num_heads, head_dim)
            difference = target - prediction
            squared_error_sum += difference.double().square().sum()
            target_squared_sum += target.double().square().sum()
            pred_squared_sum += prediction.double().square().sum()
            element_count += target.numel()

    mse = (squared_error_sum / element_count).item()
    relative_error = torch.sqrt(squared_error_sum / target_squared_sum).item()
    norm_ratio = torch.sqrt(pred_squared_sum / target_squared_sum).item()
    return {
        "mse": mse,
        "relative_frobenius_error": relative_error,
        "norm_ratio": norm_ratio,
    }


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    args = parse_args()

    try:
        import torch
        from datasets import load_dataset
        from huggingface_hub import HfApi
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from littlebit.decomposition import low_rank_svd
        from littlebit.forward import littlebit_forward
        from littlebit.rotation import (
            apply_latent_rotation,
            compute_joint_itq_rotation,
        )
        from littlebit.scaling import initialize_scaling_vectors
        from littlebit.ste import STEBinary
    except (ImportError, RuntimeError):
        LOGGER.exception(
            "A required inference package is unavailable; "
            "rebuild the project container."
        )
        return 1

    try:
        if torch.version.hip is None:
            LOGGER.error("This experiment requires a ROCm-enabled PyTorch build.")
            return 1
        if not torch.cuda.is_available():
            LOGGER.error("No ROCm GPU is visible to PyTorch.")
            return 1
        device = torch.device("cuda")
    except RuntimeError:
        LOGGER.exception("PyTorch could not initialize the ROCm device.")
        return 1

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    LOGGER.info(
        "Loading %s at revision %s on %s",
        MODEL_ID,
        MODEL_REVISION,
        device,
    )

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        model.to(device)
        model.eval()

        dataset_info = HfApi().dataset_info(
            repo_id=DATASET_ID,
            revision=args.dataset_revision,
        )
        dataset_revision = dataset_info.sha
        dataset = load_dataset(
            DATASET_ID,
            DATASET_CONFIG,
            split=DATASET_SPLIT,
            revision=dataset_revision,
        )
        LOGGER.info("WikiText train dataset commit: %s", dataset_revision)

        use_qnorm = args.objective == "q_norm_mse"
        if use_qnorm:
            (
                train_hidden,
                train_targets,
                validation_hidden,
                validation_targets,
                train_qnorm_targets,
                validation_qnorm_targets,
            ) = collect_calibration_data(
                torch,
                tokenizer,
                model,
                dataset,
                device,
                args.calibration_seed,
                capture_qnorm=True,
            )
        else:
            train_hidden, train_targets, validation_hidden, validation_targets = (
                collect_calibration_data(
                    torch,
                    tokenizer,
                    model,
                    dataset,
                    device,
                    args.calibration_seed,
                    capture_qnorm=False,
                )
            )
            train_qnorm_targets = None
            validation_qnorm_targets = None

        attn0 = model.model.layers[0].self_attn
        projection = attn0.q_proj
        num_heads = model.config.num_attention_heads
        head_dim = model.config.head_dim
        q_norm_frozen = None
        if use_qnorm:
            q_norm_frozen = attn0.q_norm
            q_norm_frozen.requires_grad_(False)
            q_norm_frozen.eval()
        weight = projection.weight.detach().to(dtype=torch.float32)
        projection_bias = (
            None
            if projection.bias is None
            else projection.bias.detach().to(device=device, dtype=torch.float32)
        )
        U_initial, V_initial = low_rank_svd(weight, rank=RANK)
        itq_diagnostics = None
        if args.use_itq:
            R, itq_diagnostics = compute_joint_itq_rotation(
                U_initial,
                V_initial,
                n_iter=args.itq_iters,
                seed=args.itq_seed,
                return_diagnostics=True,
            )
            U_rotated, V_rotated = apply_latent_rotation(U_initial, V_initial, R)
            product_error = (
                torch.linalg.norm(
                    U_rotated @ V_rotated - U_initial @ V_initial,
                    ord="fro",
                )
                / torch.linalg.norm(U_initial @ V_initial, ord="fro")
            ).item()
            itq_diagnostics["product_preservation_relative_error"] = product_error
            U_initial, V_initial = U_rotated, V_rotated
        u1_column, u2_initial, v1_initial, v2_initial = (
            initialize_scaling_vectors(U_initial, V_initial)
        )
        U = torch.nn.Parameter(U_initial.detach().clone())
        V = torch.nn.Parameter(V_initial.detach().clone())
        scales = (
            torch.nn.Parameter(u1_column.transpose(0, 1).detach().clone()),
            torch.nn.Parameter(u2_initial.detach().clone()),
            torch.nn.Parameter(v1_initial.detach().clone()),
            torch.nn.Parameter(v2_initial.detach().clone()),
        )
        u1, u2, v1, v2 = scales
        trainable_parameters = (U, V, *scales)

        parameters = (U, V, u1, u2, v1, v2)
        initial_train_metrics = evaluate_output_error(
            torch,
            train_hidden,
            train_targets,
            parameters,
            device,
            projection_bias,
        )
        initial_validation_metrics = evaluate_output_error(
            torch,
            validation_hidden,
            validation_targets,
            parameters,
            device,
            projection_bias,
        )

        initial_qnorm_train_metrics = None
        initial_qnorm_validation_metrics = None
        if use_qnorm:
            initial_qnorm_train_metrics = evaluate_output_error(
                torch,
                train_hidden,
                train_qnorm_targets,
                parameters,
                device,
                projection_bias,
                q_norm=q_norm_frozen,
                num_heads=num_heads,
                head_dim=head_dim,
            )
            initial_qnorm_validation_metrics = evaluate_output_error(
                torch,
                validation_hidden,
                validation_qnorm_targets,
                parameters,
                device,
                projection_bias,
                q_norm=q_norm_frozen,
                num_heads=num_heads,
                head_dim=head_dim,
            )

        optimizer = torch.optim.Adam(
            trainable_parameters,
            lr=LEARNING_RATE,
        )
        rng = torch.Generator(device="cpu").manual_seed(args.seed)
        coverage = {"U": 0.0, "V": 0.0}
        gradient_norm_sum = {"U": 0.0, "V": 0.0}
        update_norm_sum = {"U": 0.0, "V": 0.0}
        gradient_steps = {"U": 0, "V": 0}
        interval_counts = {
            "U": 0,
            "V": 0,
        }
        total_entries = {"U": U.numel(), "V": V.numel()}

        for step in range(OPTIMIZATION_STEPS):
            indices = sample_minibatch_indices(
                torch,
                train_hidden.shape[0],
                MINIBATCH_TOKENS,
                rng,
            )
            hidden = train_hidden[indices].to(device=device)
            target = (
                train_qnorm_targets[indices].to(device=device)
                if use_qnorm
                else train_targets[indices].to(device=device)
            )
            optimizer.zero_grad(set_to_none=True)
            prediction = littlebit_forward(
                hidden,
                STEBinary.apply(U),
                STEBinary.apply(V),
                u1,
                u2,
                v1,
                v2,
            )
            if projection_bias is not None:
                prediction = prediction + projection_bias
            if use_qnorm:
                prediction = apply_post_qnorm(prediction, q_norm_frozen, num_heads, head_dim)
            loss = torch.mean((target - prediction).square())
            if not torch.isfinite(loss).item():
                raise RuntimeError("Output-reconstruction loss became non-finite")
            loss.backward()
            if U.grad is None or V.grad is None:
                raise RuntimeError("U and V must both receive STE gradients")

            for name, parameter in (("U", U), ("V", V)):
                active = (parameter.detach() > -1) & (parameter.detach() < 1)
                interval_counts[name] += int(active.sum().item())
                coverage[name] += active.float().mean().item()
                gradient_norm_sum[name] += torch.linalg.vector_norm(
                    parameter.grad
                ).item()
                gradient_steps[name] += 1

            U_before_step = U.detach().clone()
            V_before_step = V.detach().clone()
            optimizer.step()
            update_norm_sum["U"] += torch.linalg.vector_norm(U - U_before_step).item()
            update_norm_sum["V"] += torch.linalg.vector_norm(V - V_before_step).item()

            if (step + 1) % 100 == 0:
                LOGGER.info(
                    "Step %d/%d: output MSE %.8f",
                    step + 1,
                    OPTIMIZATION_STEPS,
                    loss.item(),
                )

        trained_parameters = (U, V, u1, u2, v1, v2)
        train_metrics = evaluate_output_error(
            torch,
            train_hidden,
            train_targets,
            trained_parameters,
            device,
            projection_bias,
        )
        validation_metrics = evaluate_output_error(
            torch,
            validation_hidden,
            validation_targets,
            trained_parameters,
            device,
            projection_bias,
        )
        final_qnorm_train_metrics = None
        final_qnorm_validation_metrics = None
        if use_qnorm:
            final_qnorm_train_metrics = evaluate_output_error(
                torch,
                train_hidden,
                train_qnorm_targets,
                trained_parameters,
                device,
                projection_bias,
                q_norm=q_norm_frozen,
                num_heads=num_heads,
                head_dim=head_dim,
            )
            final_qnorm_validation_metrics = evaluate_output_error(
                torch,
                validation_hidden,
                validation_qnorm_targets,
                trained_parameters,
                device,
                projection_bias,
                q_norm=q_norm_frozen,
                num_heads=num_heads,
                head_dim=head_dim,
            )
        torch.cuda.synchronize(device)

        gradient_diagnostics = {
            "ste_active_interval_fraction_mean": {
                name: coverage[name] / gradient_steps[name]
                for name in ("U", "V")
            },
            "ste_active_interval_element_fraction": {
                name: interval_counts[name]
                / (total_entries[name] * OPTIMIZATION_STEPS)
                for name in ("U", "V")
            },
            "gradient_l2_norm_mean_per_step": {
                name: gradient_norm_sum[name] / gradient_steps[name]
                for name in ("U", "V")
            },
            "update_l2_norm_mean_per_step": {
                name: update_norm_sum[name] / OPTIMIZATION_STEPS
                for name in ("U", "V")
            },
        }
        sampling_configuration = {
            "method": "seeded_shuffle_of_wikitext_train_documents",
            "seed": args.seed,
            "calibration_seed": args.calibration_seed,
            "document_boundaries": "top-level WikiText headings",
            "chunk_length_tokens": CHUNK_LENGTH,
            "chunks_do_not_cross_documents": True,
            "calibration_token_count": CALIBRATION_TOKENS,
            "train_token_count": TRAINING_TOKENS,
            "validation_token_count": VALIDATION_TOKENS,
            "minibatch_tokens": MINIBATCH_TOKENS,
            "minibatch_sampling": "seeded sampling with replacement",
            "captured_tensor_storage": "detached FP32 CPU tensors",
        }
        metadata = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "dataset_id": DATASET_ID,
            "dataset_config": DATASET_CONFIG,
            "dataset_split": DATASET_SPLIT,
            "dataset_revision": dataset_revision,
            "projection_path": PROJECTION_PATH,
            "rank": RANK,
            "seed": args.seed,
            "calibration_seed": args.calibration_seed,
            "use_itq": args.use_itq,
            "itq_configuration": (
                {
                    "n_iter": args.itq_iters,
                    "itq_seed": args.itq_seed,
                }
                if args.use_itq
                else None
            ),
            "itq_diagnostics": itq_diagnostics,
            "objective": "post_q_norm_mse" if use_qnorm else "output_reconstruction_mse",
            "q_norm_configuration": (
                {
                    "q_norm_eps": float(q_norm_frozen.eps),
                    "num_attention_heads": num_heads,
                    "head_dim": head_dim,
                    "q_norm_trainable": False,
                }
                if use_qnorm
                else None
            ),
            "sampling_configuration": sampling_configuration,
            "split_sizes_tokens": {
                "train": train_hidden.shape[0],
                "validation": validation_hidden.shape[0],
            },
            "optimizer": {
                "name": "Adam",
                "learning_rate": LEARNING_RATE,
                "optimization_steps": OPTIMIZATION_STEPS,
            },
            "gradient_diagnostics": gradient_diagnostics,
        }

        checkpoint = {
            "U": U.detach().cpu(),
            "V": V.detach().cpu(),
            "u1": u1.detach().cpu(),
            "u2": u2.detach().cpu(),
            "v1": v1.detach().cpu(),
            "v2": v2.detach().cpu(),
            "metadata": metadata,
        }
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, args.checkpoint)

        result = {
            "metadata": metadata,
            "initial_train_output_metrics": initial_train_metrics,
            "final_train_output_metrics": train_metrics,
            "initial_validation_output_metrics": initial_validation_metrics,
            "final_validation_output_metrics": validation_metrics,
            "initial_train_qnorm_metrics": initial_qnorm_train_metrics,
            "final_train_qnorm_metrics": final_qnorm_train_metrics,
            "initial_validation_qnorm_metrics": initial_qnorm_validation_metrics,
            "final_validation_qnorm_metrics": final_qnorm_validation_metrics,
            "gradient_diagnostics": gradient_diagnostics,
            "checkpoint_path": str(args.checkpoint),
        }
        args.result_path.parent.mkdir(parents=True, exist_ok=True)
        with args.result_path.open("w", encoding="utf-8") as result_file:
            json.dump(result, result_file, indent=2)
            result_file.write("\n")

        print(f"Objective: {metadata['objective']}")
        print(f"Train tokens: {train_hidden.shape[0]:,}")
        print(f"Validation tokens: {validation_hidden.shape[0]:,}")
        print(f"Initial train output MSE: {initial_train_metrics['mse']:.8f}")
        print(f"Final train output MSE: {train_metrics['mse']:.8f}")
        print(
            "Initial validation output MSE: "
            f"{initial_validation_metrics['mse']:.8f}"
        )
        print(f"Final validation output MSE: {validation_metrics['mse']:.8f}")
        print(f"Checkpoint: {args.checkpoint}")
        print(f"Metrics: {args.result_path}")
        LOGGER.info("Output-reconstruction QAT completed on %s", device)
    except (OSError, RuntimeError, ValueError, ImportError, AttributeError):
        LOGGER.exception(
            "Output-reconstruction QAT failed. Check model/dataset access, "
            "authentication, revisions, and available GPU memory."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
