# Reproducible runs

For every run, record the container image tag, host driver/runtime, GPU,
Hugging Face model ID and immutable commit revision, prompt, and generation
arguments. Preserve the script's complete console output with the experiment
notes. Do not rely on a floating `main` revision for comparisons.

The repository pins its Hugging Face dependencies in `requirements.txt` and
inherits PyTorch/ROCm from the pinned base image. A complete transitive
environment snapshot should be generated inside the built container, never
from a host Python environment:

```bash
docker compose run --rm dev python -m pip freeze \
  > locks/rocm7.2.4-py3.12.txt
```

Keep local snapshots and outputs out of version control unless they have been
reviewed and intentionally prepared for publication.
