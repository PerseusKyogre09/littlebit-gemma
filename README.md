# LittleBit Gemma experiments

A reproducible, ROCm-containerized workspace for researching LittleBit and
LittleBit-2 sub-1-bit LLM compression. This repository currently provides
environment validation and an uncompressed Gemma 3 270M inference baseline;
the compression algorithm is not implemented.

## Hardware and software target

The documented test machine is:

- AMD Radeon RX 9060 XT with 16 GB VRAM
- AMD Ryzen 5 7500F
- 16 GB system RAM
- Omarchy on Arch Linux

The container uses AMD's ROCm PyTorch image. Host GPU access still depends on a
working AMDGPU/ROCm-compatible host driver and Docker access to `/dev/kfd` and
`/dev/dri`. Container/device compatibility should be validated on the host
using the steps below; a container cannot replace or configure the host driver.

## Isolation and data policy

All Python packages are installed into the Docker image, not into a host
interpreter or virtual environment. The project's `.venv` and `venv` are
excluded from both Docker build context and Git. The Hugging Face cache is
persisted separately at `~/.cache/huggingface` and is not part of this
repository.

Do not commit model weights, datasets, credentials, or experiment outputs.
Ignore rules cover common weight/data/output paths and file types. Store any
local results under `experiments/` or `outputs/`; both are excluded from Git
and Docker build context.

## Requirements

- Docker Engine with the Compose v2 plugin
- Linux host with working AMDGPU/ROCm device nodes
- Access to `/dev/kfd` and `/dev/dri` for the user running Docker
- Hugging Face account with access to Gemma 3 (for baseline download/inference)

Check that the GPU device nodes exist before building:

```bash
ls -l /dev/kfd /dev/dri
docker compose version
```

## Build and start

From the repository root:

```bash
docker compose build
docker compose run --rm dev
```

The image is based on
`rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.9.1`.
`requirements.txt` pins the Hugging Face libraries and intentionally does not
list or reinstall PyTorch; PyTorch/ROCm come from the base image.

Compose passes `/dev/kfd` and `/dev/dri` into the container, mounts this
project at `/workspace`, and mounts the host Hugging Face cache at
`/root/.cache/huggingface` in the container.

## Validate the GPU environment

Run the end-to-end checks from the repository root:

```bash
docker compose run --rm dev python scripts/check_environment.py
```

The script reports the PyTorch/ROCm versions and GPU, then tests GPU matrix
multiplication, autograd, and SVD. It exits nonzero with the failing operation
if ROCm/GPU access or any test is unavailable. CPU-only runs are not considered
a successful environment check.

## Download Gemma 3 270M

Gemma model access may require accepting Google's Gemma terms on Hugging Face.
Authenticate interactively inside the container; Hugging Face credentials are
stored in the persistent cache, not in the project:

```bash
docker compose run --rm dev hf auth login
```

Download the instruct checkpoint into the shared Hugging Face cache:

```bash
docker compose run --rm dev hf download google/gemma-3-270m-it
```

For repeatable runs, select and record an immutable Hugging Face commit hash
instead of relying on the moving `main` revision:

```bash
docker compose run --rm dev hf download google/gemma-3-270m-it --revision <commit-hash>
```

The angle-bracketed value is a placeholder; replace it with the checkpoint
revision you intend to use.

## Run the inference baseline

```bash
docker compose run --rm dev python scripts/run_baseline.py \
  --model-id google/gemma-3-270m-it \
  --revision <commit-hash> \
  --max-new-tokens 64
```

Replace `<commit-hash>` with the same immutable revision used for the download.
Omit `--revision` for a convenience run against the current `main` revision;
that is not an immutable reproduction. The baseline uses greedy decoding,
reports the total and trainable parameter counts, generated text, and peak
allocated/reserved GPU memory. `--device auto` selects ROCm GPU when available
and otherwise falls back to CPU; pass `--device cuda` to require a GPU or
`--device cpu` to force CPU. The model weights stay in the shared HF cache.

Record the command, model revision, container image, hardware, and console
metrics for each experiment. `experiments/` and `outputs/` are local-only by
default; review files before changing ignore rules or publishing results.

## Project layout

```text
configs/          Experiment configuration files
docs/             Research and reproducibility notes
experiments/      Local experiment outputs (ignored)
locks/            Environment lock artifacts
scripts/          Environment check and inference baseline
src/littlebit/    Research package
tests/            Automated tests
```

## Reproducibility notes

- Use the provided container instead of installing packages into a host Python
  environment.
- Keep the base image tag, pinned Hugging Face dependencies, model revision,
  prompt, and generation settings with any result.
- GPU kernels and numerical results can vary with host driver, hardware, and
  runtime versions; record those details when comparing runs.
- The `locks/` directory is reserved for environment-specific lock snapshots.
  Do not generate one from a host environment: capture it from the built
  container if a complete transitive package snapshot is needed.
