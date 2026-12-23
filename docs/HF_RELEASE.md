# Hugging Face release notes and integrity

This document records the release policy, license choice, artifact list and
SHA-256 verification workflow for the `qwen4-e1-smooth12` model release.

- **Model repository:** [`off-engineering/Qwen4-35B-A3B-shifter-gfx11`](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11)
- **Publishing namespace:** organization [`off-engineering`](https://huggingface.co/off-engineering) (publishing organization `off-engineering`)
- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **EXL3 baseline:** [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3)
- **Inference engine:** [`noguerol/shifter-gfx11`](https://github.com/noguerol/shifter-gfx11) (fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m))
- **External Engram companion:** [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, 21.76 GB; not duplicated here). The tested BF16 vision projector (`mmproj-Qwen4-35B-A3B-BF16.gguf`) from that repo IS included in the model repo; `HX_VISION_I8=1` performs INT8 quantization on load (no separate INT8 mmproj file).
- **Release status:** **private until public launch**. The remote repo currently reports `private: true`; keep it private until the GitHub repository is published and the owner explicitly approves making the model repo public. Files, evaluations, LFS OIDs/sizes and SHA-256 are staged in the private repo; verify them before flipping visibility. `quantization_config.json` uses integer `bits: 3` as required by the Transformers/HF config schema (the checkpoint remains mixed 2.5/3.0 bpw).

## License decision: Apache-2.0

The release is published under **Apache License 2.0**:

- `Qwen/Qwen4-35B-A3B` declares `license: apache-2.0`.
- `turboderp/Qwen4-35B-A3B-exl3` declares `license: apache-2.0` and `base_model: Qwen/Qwen4-35B-A3B`.
- `shifter-780m` / `shifter-gfx11` code carries the Apache License 2.0 (`LICENSE`).
- The derived checkpoint, overlays and adapted MTP drafter are therefore
  distributed under Apache-2.0, with attribution retained in `NOTICE` and in the
  model card (`README.md` on Hugging Face).

`NOTICE` credits Qwen, `turboderp/Qwen4-35B-A3B-exl3`, `busterwood/shifter-780m`,
and `unsloth/Qwen4-35B-A3B-GGUF`, and states that the project is not affiliated
with or endorsed by Qwen, Alibaba, Unsloth or AMD. Third-party components retain
their own licenses and notices.

## Published artifact list

The Hugging Face model repository contains:

- `model-00001-of-00002.safetensors` (8,002,711,360 B, SHA-256 `4ba3091745612e4e08c1a6162031898dd970dac3b4440a69e4566a3263f7ca6f`)
- `model-00002-of-00002.safetensors` (6,870,081,980 B, SHA-256 `3375435d3a10b8f1d2c97b42be52a90f11b349b95745d45fc8e52153cf9ced9c`)
- `mtp3.safetensors` (365,765,744 B, SHA-256 `03356674c1ece9bfd01ad58b429b12e8935004a56590cd1ba3e650f54838527a`) — canonical shard referenced by `model.safetensors.index.json`; contains the promoted `mtp3-e6-balanced` weights.
- `lut3g64-v2.bin` (583,894,325 B, SHA-256 `446a686053960dff599600f18d7ae1e95ec2375b687d506ae5f23231aba4bcc4`)
- `e5_routers_top6_z8.bin` (41,943,040 B, SHA-256 `31a81ef2a2be020d23c8d582a5924a75b42d889ff4e0af1c02fab258391be1c6`)
- `mmproj-Qwen4-35B-A3B-BF16.gguf` (902,822,048 B, SHA-256 `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a`) — tested vision projector (BF16 source; `HX_VISION_I8=1` quantizes it on load; no separate INT8 file exists)
- `config.json`, `configuration.json`, `generation_config.json`, `model.safetensors.index.json`, `quantization_config.json`, tokenizer/template/config files (`tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `tiktoken.model`, `chat_template.jinja`, `preprocessor_config.json`, `processor_config.json`, `video_preprocessor_config.json`)
- `LICENSE`, `NOTICE`, `README.md` (model card)
- `SHA256SUMS` (GNU `sha256sum -c` format, covers every file except itself)

**Not shipped in this repo:** the stock base MTP weights, other MTP drafts, and the
21.76 GB SSD Engram table. The Engram table used by
the release service is external:
`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` → `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`
(21,760,487,616 B, SHA-256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`).
The vision projector `mmproj-Qwen4-35B-A3B-BF16.gguf` is included in this repo
(from the same ISTA-DASLab repo, Apache-2.0).

> **Why `mtp3.safetensors` and not `mtp3-e6-balanced.safetensors`?**
> `model.safetensors.index.json` maps the 3,131 MTP tensors to `mtp3.safetensors`.
> Hugging Face repos do not preserve symlinks, so the release ships the promoted
> balanced weights under that canonical name. Its SHA-256 matches the promoted
> balanced weights. The EXL3
> loader also auto-discovers any `mtp*.safetensors` in the model directory.

## SHA-256 workflow

From a completed staging directory (or after downloading the repo):

```sh
# Generate for every file except the checksum file itself
find . -maxdepth 1 -type f ! -name SHA256SUMS -printf '%f\n' \
  | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done > SHA256SUMS

# Verify (must print OK for every file)
sha256sum -c SHA256SUMS
```

On Hugging Face, LFS file metadata also stores the SHA-256 OID for each large
file (for example `https://huggingface.co/api/models/off-engineering/Qwen4-35B-A3B-shifter-gfx11/tree/main`).
Cross-check the API/LFS `oid` values against `SHA256SUMS`; the checksum file is
the offline integrity reference covering both LFS blobs and small config files.

## Publishing commands

Using the authenticated `hf` CLI:

```sh
# 1. Create a private repo while preparing and verifying
hf repos create off-engineering/Qwen4-35B-A3B-shifter-gfx11 --type model --private --exist-ok

# 2. Upload the entire staging directory (resumable)
hf upload off-engineering/Qwen4-35B-A3B-shifter-gfx11 . . \
  --repo-type model --commit-message "Release qwen4-e1-smooth12 (EXL3 2.5/3.0) + overlays + balanced MTP"

# 3. Verify metadata, sizes and LFS SHA-256 OIDs
hf models info off-engineering/Qwen4-35B-A3B-shifter-gfx11

# 4. Make public only after verification and explicit owner confirmation
hf repos settings off-engineering/Qwen4-35B-A3B-shifter-gfx11 --public
```

The GitHub README/model card link to the public HF repo and the baseline-comparison
docs. Verified remote OIDs/sizes match `SHA256SUMS`.
