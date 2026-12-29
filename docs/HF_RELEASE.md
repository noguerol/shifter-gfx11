# Hugging Face release notes and integrity — v0.4.0 (2026-12-29)

Repository: [`off-engineering/Qwen4-35B-A3B-shifter-gfx11`](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11).

- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **Inference engine:** [`noguerol/shifter-gfx11`](https://github.com/noguerol/shifter-gfx11) (fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)) — release v0.4.0.
- **External companion (not duplicated):** [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB), SHA-256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`.
- **Contents:** one checkpoint, `q2pro-2bpw/` (Q2-PRO 2.0 bpw + `mtp3-q2pro-ft`; weights, MTP, overlays, mmproj, config/tokenizer), plus root README, SHA256SUMS, LICENSE, NOTICE, banners and `evals/`. Legacy 3.0/2.5 bpw checkpoint removed.
- **Schema note:** `quantization_config.json` uses integer `"bits": 3` for HF compatibility; per-tensor rates remain experts 3.0/2.5/2.0, dense/shared 7, head 4, vision 6, MTP 3.

## License

Apache-2.0 (`LICENSE`, `NOTICE`). Not affiliated with or endorsed by Qwen, Alibaba, Unsloth, ISTA-DASLab or AMD.

## Artifacts — `q2pro-2bpw/`

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `model-00001-of-00002.safetensors` | 8,519,397,251 | `ff5d4714d39ac8a0950c70a82b907acbe8e8ade4c0fbff47205e3973142099c4` |
| `model-00002-of-00002.safetensors` | 4,944,104,007 | `3bb553992ec0ecd57955fe1a3bce05dcf117d6a2ee2d6f14c4cf19baf5ad0b6d` |
| `mtp3.safetensors` (`mtp3-q2pro-ft`) | 365,765,744 | `ae3beb29705a9747f396c6f97f6cc63580b82f53946c2ada361268f4c82dcede` |
| `lut3g64-v2.bin` | 583,894,325 | `446a686053960dff599600f18d7ae1e95ec2375b687d506ae5f23231aba4bcc4` |
| `e5_routers_top6_z8.bin` | 41,943,040 | `31a81ef2a2be020d23c8d582a5924a75b42d889ff4e0af1c02fab258391be1c6` |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` | 902,822,048 | `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a` |

Plus configs/tokenizer/template/processor, `LICENSE`, `README-tokenizer.md`.

**Parameters (verified):** 40 layers, hidden 2048, 16 attention heads / 2 KV heads, head dim 256, 256 experts top-8, shared expert 512, vocab 248,320, 1 MTP layer; experts 12×3.0 + 16×2.5 + 12×2.0 (avg 2.50 bpw), dense/shared 7, head 4, vision 6, MTP 3, embedding 6; 12.54 GiB shards + 0.34 GiB MTP = **12.88 GiB**; **12.72 GiB** resident (`moe_experts=9.66 GiB`, arenas 11.07 GiB).

**Root additions in v0.4.0:** updated simplified README, `evals/profiles-16-24gb-20261229.json`, Strix Halo speed artifacts, refreshed `SHA256SUMS`.

## Integrity

From the staging directory (or after download):

```sh
find . -type f ! -name SHA256SUMS -printf '%P\n' \
  | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done > SHA256SUMS
sha256sum -c SHA256SUMS
```

Publish updates with `hf upload <repo> <file/folder> <path> --repo-type model`; re-upload `SHA256SUMS` last. Cross-check LFS `oid`/sizes via the Hub tree API.
