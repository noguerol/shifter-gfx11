# Reproducible BF16 → EXL3 Qwen4 pipeline

This directory contains the encoder-side pipeline needed to rebuild the full
40-layer Qwen4 checkpoint from the BF16 master (no hybrid layer inheritance):

- `hx/exl3_pipeline/build_unified.py`: driver/validator.
- `hx/exl3_pipeline/exllamav3_qwen4.patch`: minimal fixes on top of exllamav3
  commit `4a6d9e2` (integral recipe rates passed to the pybind encoder,
  external Engram runtime mode `EXL3_SKIP_NGRAM=1`, and a stable Cholesky solve
  path for refit on ROCm).
- `hx/exl3_pipeline/qwen4_q2pro.yaml`: reference mixed-precision recipe
  (dense/attention 7 bpw; experts 3.0/2.5/2.0 per layer; head 4; MTP 3;
  vision 6; embedding 6 via the recompile step).

## Requirements

- A BF16 Qwen4 HF directory (`config.json`, `model.safetensors.index.json`, shards)
  with all 40 language layers and the `mtp.*`/`model.visual.*` tensors.
- An exllamav3 checkout and a Python environment with PyTorch + CUDA/ROCm
  matching the GPU. The extension is compiled in place for the target GPU
  (e.g. `--arch 12.1` for GB10, or HIP build for ROCm RDNA).
- PyYAML, safetensors, tokenizers, Pillow and the usual exllamav3 requirements.
- Python development headers for the interpreter used by the build/Triton (on
  minimal images install `python3-dev`/`libpython3-dev`, or pass `--include-dir`
  pointing at the extracted headers when compiling the CUDA extension/Triton
  helpers). CUDA builds need `CUDA_HOME` and `TORCH_CUDA_ARCH_LIST` (the driver
  sets `--arch`, default `12.1`).

## 1. Plan check (CPU, no GPU)

```bash
python hx/exl3_pipeline/build_unified.py \
  --check-plan \
  --bf16-dir /path/Qwen4-35B-A3B-BF16 \
  --recipe hx/exl3_pipeline/qwen4_q2pro.yaml
```

Checks the 40 layers, expert count, recipe coverage and allowed bitrates.

## 2. Smoke / partial conversion

```bash
python hx/exl3_pipeline/build_unified.py \
  --bf16-dir /path/Qwen4-35B-A3B-BF16 \
  --out-dir /path/Qwen4-EXL3-smoke \
  --work-dir /path/work-smoke \
  --exllama-dir /path/exllamav3 \
  --recipe hx/exl3_pipeline/qwen4_q2pro.yaml \
  --devices 0 --max-module 8
```

`--max-module N` stops after N modules for encoder bring-up (the encoder itself
exits before final shards); use `--check-smoke --work-dir PATH` afterwards to
verify that `qtensors/*.safetensors` contain EXL3 `trellis` tensors. In a
from-scratch environment pass `--build-ext` (and `--include-dir` if Python
headers live in a venv) to compile the CUDA/ROCm extension first.

## 3. Full 40/40 conversion

```bash
python hx/exl3_pipeline/build_unified.py \
  --bf16-dir /path/Qwen4-35B-A3B-BF16 \
  --out-dir /path/Qwen4-EXL3-unified \
  --work-dir /path/work-unified \
  --exllama-dir /path/exllamav3 \
  --recipe hx/exl3_pipeline/qwen4_q2pro.yaml \
  --devices 0 \
  --head-bits 4 --mtp-bits 3 --vision-bits 6 --embed-bits 6 \
  --report /path/unified-report.json
```

The driver:
1. applies `exllamav3_qwen4.patch` idempotently and auto-stages a symlink input
   directory when the BF16 master keeps its tokenizer under `tokenizer-compat/`;
2. runs `convert.py` with `EXL3_SKIP_NGRAM=1` (the external Engram table is
   supplied at runtime), `-eb 16` during calibration, the recipe and pinned
   calibration shape (`--cal-rows 250 --cal-cols 2048`);
3. runs `util/recompile.py -eb 6` into a temporary directory and swaps it into
   the output, avoiding the direct `-eb 6` conversion crash;
4. validates `quantization_config.json`: 40 layers, 256 experts × 3 tensors per
   layer at the recipe bitrate, dense projections at 7 bpw, `lm_head` at
   `head_bits`, shards and index present; writes a JSON report.

Resume an interrupted conversion with `--resume` and the same work/output dirs.

## 4. Validate an existing output

```bash
python hx/exl3_pipeline/build_unified.py \
  --check-output \
  --bf16-dir /path/Qwen4-35B-A3B-BF16 \
  --recipe hx/exl3_pipeline/qwen4_q2pro.yaml \
  --out-dir /path/Qwen4-EXL3-unified
```

After conversion, re-distill routers (`e5_routers_top6_z8`), MTP (`train_e6_mtp_ft.py`)
and dense LUT3/LUT2 packs against the new checkpoint as separate F4 calibration
steps, then run the full quality/perplexity/long-context gate before publishing.
