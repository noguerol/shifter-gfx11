# Hugging Face release notes and integrity (v0.3.0)

This document records the release policy, license, artifact list and SHA-256 workflow for
[`off-engineering/Qwen4-35B-A3B-shifter-gfx11`](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11).

- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **Legacy EXL3 baseline:** [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3)
- **Inference engine:** [`noguerol/shifter-gfx11`](https://github.com/noguerol/shifter-gfx11) (fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m))
- **External Engram companion:** [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, 21.76 GB, SHA-256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`; not duplicated here).
- **Release status:** **public.** Root holds the legacy 3.0/2.5 bpw `qwen4-e1-smooth12` checkpoint; `q2pro-2bpw/` holds the new Q2-PRO 2.0 bpw checkpoint (self-contained: weights, MTP, overlays, mmproj, config/tokenizer). `SHA256SUMS` covers every file recursively except itself.
- **Schema note:** `quantization_config.json` uses integer `"bits": 3` for Transformers/HF schema compatibility; the EXL3 loader reads actual per-tensor rates (Q2-PRO: 2.0/2.5/3.0 expert layers; legacy: 2.5/3.0).

## License

Apache License 2.0 (`LICENSE`, `NOTICE`). `NOTICE` credits Qwen, `turboderp/Qwen4-35B-A3B-exl3`,
`busterwood/shifter-780m` and `unsloth/Qwen4-35B-A3B-GGUF`; not affiliated with or endorsed by Qwen,
Alibaba, Unsloth, ISTA-DASLab or AMD. Third-party components retain their licenses.

## Published artifacts

### Primary: `q2pro-2bpw/` (Q2-PRO 2.0 bpw, Q2-PRO + `mtp3-q2pro-ft`)

- `q2pro-2bpw/model-00001-of-00002.safetensors` — 8,519,397,251 B — SHA-256 `ff5d4714d39ac8a0950c70a82b907acbe8e8ade4c0fbff47205e3973142099c4`
- `q2pro-2bpw/model-00002-of-00002.safetensors` — 4,944,104,007 B — SHA-256 `3bb553992ec0ecd57955fe1a3bce05dcf117d6a2ee2d6f14c4cf19baf5ad0b6d`
- `q2pro-2bpw/mtp3.safetensors` — 365,765,744 B — SHA-256 `ae3beb29705a9747f396c6f97f6cc63580b82f53946c2ada361268f4c82dcede` (`mtp3-q2pro-ft`)
- `q2pro-2bpw/lut3g64-v2.bin` — 583,894,325 B — SHA-256 `446a686053960dff599600f18d7ae1e95ec2375b687d506ae5f23231aba4bcc4`
- `q2pro-2bpw/e5_routers_top6_z8.bin` — 41,943,040 B — SHA-256 `31a81ef2a2be020d23c8d582a5924a75b42d889ff4e0af1c02fab258391be1c6`
- `q2pro-2bpw/mmproj-Qwen4-35B-A3B-BF16.gguf` — 902,822,048 B — SHA-256 `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a`
- `q2pro-2bpw/config.json`, `configuration.json`, `generation_config.json`, `model.safetensors.index.json`, `quantization_config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `tiktoken.model`, `chat_template.jinja`, `preprocessor_config.json`, `processor_config.json`, `video_preprocessor_config.json`, `encoding_qwen4.py`, `processing_qwen4.py`, `qwen4_detector.py`, `tokenization_qwen4.py`, `LICENSE`, `README-tokenizer.md`.

### Legacy: root checkpoint (`qwen4-e1-smooth12`, 3.0/2.5 bpw)

- `model-00001-of-00002.safetensors` — 8,002,711,360 B — SHA-256 `4ba3091745612e4e08c1a6162031898dd970dac3b4440a69e4566a3263f7ca6f`
- `model-00002-of-00002.safetensors` — 6,870,081,980 B — SHA-256 `3375435d3a10b8f1d2c97b42be52a90f11b349b95745d45fc8e52153cf9ced9c`
- `mtp3.safetensors` — 365,765,744 B — SHA-256 `03356674c1ece9bfd01ad58b429b12e8935004a56590cd1ba3e650f54838527a` (`mtp3-e6-balanced`)
- `lut3g64-v2.bin`, `e5_routers_top6_z8.bin`, `mmproj-Qwen4-35B-A3B-BF16.gguf` — same hashes as above
- `config.json`, `configuration.json`, `generation_config.json`, `model.safetensors.index.json`, `quantization_config.json`, tokenizer/template files.

### Shared root

- `README.md` (model card), `SHA256SUMS`, `LICENSE`, `NOTICE`, `off-shifter-gfx11-banner-1200.png`, `off-shifter-gfx11-banner.svg`, `evals/` (Q2-PRO + legacy + baseline raw JSONL/summaries).

Not shipped: stock/base MTP weights, experimental MTP variants, and the 21.76 GB external Engram table.

## SHA-256 workflow

From the staging directory (or after downloading the repo), recursively covering both checkpoints and `evals/`:

```sh
find . -type f ! -name SHA256SUMS -printf '%P\n' \
  | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done > SHA256SUMS
sha256sum -c SHA256SUMS
```

On the Hub, cross-check LFS `oid`/sizes via the tree API against `SHA256SUMS`.

## Publishing commands

```sh
# Upload/update new Q2-PRO folder, docs, evals and checksums (old root files stay in place)
hf upload off-engineering/Qwen4-35B-A3B-shifter-gfx11 \
  /path/to/hf-release/q2pro-2bpw q2pro-2bpw --repo-type model
hf upload off-engineering/Qwen4-35B-A3B-shifter-gfx11 \
  /path/to/hf-release/README.md README.md --repo-type model
hf upload off-engineering/Qwen4-35B-A3B-shifter-gfx11 \
  /path/to/hf-release/SHA256SUMS SHA256SUMS --repo-type model
# evals/ updated recursively; verify metadata, sizes and LFS SHA-256 OIDs
```

Old root checkpoint files are intentionally left untouched as the higher-bpw checkpoint.
