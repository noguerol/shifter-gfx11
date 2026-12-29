# Hugging Face release notes and integrity

Release policy, artifact list and SHA-256 workflow for
[`off-engineering/Qwen4-35B-A3B-shifter-gfx11`](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11).

- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **Inference engine:** [`noguerol/shifter-gfx11`](https://github.com/noguerol/shifter-gfx11) (fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m))
- **External Engram companion:** [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, 21.76 GB, SHA-256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`; not duplicated here).
- **Release status:** **public.** The repository contains one checkpoint, self-contained in `q2pro-2bpw/` (Q2-PRO 2.0 bpw + `mtp3-q2pro-ft`; weights, MTP, overlays, mmproj, configs/tokenizer). The legacy 3.0/2.5 bpw checkpoint (`qwen4-e1-smooth12`) was removed. `SHA256SUMS` covers every file recursively except itself.
- **Schema note:** `quantization_config.json` uses integer `"bits": 3` for Transformers/HF schema compatibility; the EXL3 loader reads actual per-tensor rates (experts 3.0/2.5/2.0, dense/shared 7, head 4, vision 6, MTP 3).

## License

Apache License 2.0 (`LICENSE`, `NOTICE`). `NOTICE` credits Qwen, `busterwood/shifter-780m` and
`unsloth/Qwen4-35B-A3B-GGUF`; not affiliated with or endorsed by Qwen, Alibaba, Unsloth,
ISTA-DASLab or AMD. Third-party components retain their licenses.

## Published artifacts — `q2pro-2bpw/` (only checkpoint)

- `model-00001-of-00002.safetensors` — 8,519,397,251 B — SHA-256 `ff5d4714d39ac8a0950c70a82b907acbe8e8ade4c0fbff47205e3973142099c4`
- `model-00002-of-00002.safetensors` — 4,944,104,007 B — SHA-256 `3bb553992ec0ecd57955fe1a3bce05dcf117d6a2ee2d6f14c4cf19baf5ad0b6d`
- `mtp3.safetensors` — 365,765,744 B — SHA-256 `ae3beb29705a9747f396c6f97f6cc63580b82f53946c2ada361268f4c82dcede` (`mtp3-q2pro-ft`)
- `lut3g64-v2.bin` — 583,894,325 B — SHA-256 `446a686053960dff599600f18d7ae1e95ec2375b687d506ae5f23231aba4bcc4`
- `e5_routers_top6_z8.bin` — 41,943,040 B — SHA-256 `31a81ef2a2be020d23c8d582a5924a75b42d889ff4e0af1c02fab258391be1c6`
- `mmproj-Qwen4-35B-A3B-BF16.gguf` — 902,822,048 B — SHA-256 `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a`
- `config.json`, `configuration.json`, `generation_config.json`, `model.safetensors.index.json`, `quantization_config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `tiktoken.model`, `chat_template.jinja`, `preprocessor_config.json`, `processor_config.json`, `video_preprocessor_config.json`, `encoding_qwen4.py`, `processing_qwen4.py`, `qwen4_detector.py`, `tokenization_qwen4.py`, `LICENSE`, `README-tokenizer.md`.

**Shared root:** `README.md` (model card), `SHA256SUMS`, `LICENSE`, `NOTICE`, banner PNG/SVG, `evals/`.

**Checkpoint parameters (verified against `config.json` / `quantization_config.json`):** 40 layers,
hidden 2048, 16 attention heads / 2 KV heads, head dim 256, 256 experts top-8, shared expert 512,
vocab 248,320, 1 MTP layer; experts `12×3.0 + 16×2.5 + 12×2.0` (avg 2.50 bpw), dense/shared 7,
head 4, vision 6, MTP 3, embedding 6; 12.54 GiB model shards + 0.34 GiB MTP = 12.88 GiB safetensors;
12.72 GiB engine resident (`moe_experts=9.66 GiB`, arenas 11.07 GiB).

Not shipped: stock/base MTP weights, experimental MTP variants, LUT2-G32 packs, and the 21.76 GB external Engram table.

## SHA-256 workflow

From the staging directory (or after downloading the repo), recursively covering `q2pro-2bpw/` and `evals/`:

```sh
find . -type f ! -name SHA256SUMS -printf '%P\n' \
  | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done > SHA256SUMS
sha256sum -c SHA256SUMS
```

On the Hub, cross-check LFS `oid`/sizes via the tree API against `SHA256SUMS`.

## Publishing / cleanup commands

```sh
REPO=off-engineering/Qwen4-35B-A3B-shifter-gfx11
ROOT=/path/to/hf-release/Qwen4-35B-A3B-shifter-gfx11

# Upload updated docs, banner, evals and checksums (q2pro-2bpw/ already present)
hf upload $REPO "$ROOT/README.md" README.md --repo-type model
hf upload $REPO "$ROOT/evals" evals --repo-type model
hf upload $REPO "$ROOT/off-shifter-gfx11-banner-1200.png" off-shifter-gfx11-banner-1200.png --repo-type model
hf upload $REPO "$ROOT/off-shifter-gfx11-banner.svg" off-shifter-gfx11-banner.svg --repo-type model
hf upload $REPO "$ROOT/SHA256SUMS" SHA256SUMS --repo-type model

# Remove legacy root checkpoint files (already done; kept for reference)
hf repos delete-files $REPO \
  model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
  model.safetensors.index.json mtp3.safetensors quantization_config.json \
  config.json configuration.json generation_config.json chat_template.jinja \
  merges.txt tokenizer.json tokenizer_config.json vocab.json tiktoken.model \
  preprocessor_config.json processor_config.json video_preprocessor_config.json \
  lut3g64-v2.bin e5_routers_top6_z8.bin mmproj-Qwen4-35B-A3B-BF16.gguf \
  --repo-type model --commit-message "Remove legacy 3.0/2.5 bpw checkpoint; keep q2pro-2bpw only"
```
