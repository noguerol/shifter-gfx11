#!/usr/bin/env python3
"""Reproducible BF16 -> EXL3 Qwen4 unified conversion pipeline driver.

Applies the pinned exllamav3 Qwen4 patch set, validates the BF16 master + recipe,
runs the EXL3 conversion (optionally resumable / smoke-limited), recompiles the
token embedding at the requested bits, and validates the resulting 40-layer
quantization manifest. No private paths are hard-coded.

Examples:
  python hx/exl3_pipeline/build_unified.py --check-plan \
      --bf16-dir /path/Qwen4-35B-A3B-BF16 \
      --recipe hx/exl3_pipeline/qwen4_q2pro.yaml
  python hx/exl3_pipeline/build_unified.py \
      --bf16-dir /path/Qwen4-35B-A3B-BF16 \
      --out-dir /path/Qwen4-EXL3-unified \
      --work-dir /path/work-unified \
      --exllama-dir /path/exllamav3 \
      --recipe hx/exl3_pipeline/qwen4_q2pro.yaml \
      --devices 0 --embed-bits 6 --head-bits 4 --mtp-bits 3 --vision-bits 6
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
from fnmatch import fnmatch

HERE = Path(__file__).resolve().parent
DEFAULT_PATCH = HERE / "exllamav3_qwen4.patch"
DEFAULT_RECIPE = HERE / "qwen4_q2pro.yaml"
PATCH_MARKERS = [
    ("exllamav3/conversion/convert_model.py", "isinstance(K, float) and K.is_integer()"),
    ("exllamav3/conversion/ngram.py", "EXL3_SKIP_NGRAM"),
    ("exllamav3/modules/ngram_embedding.py", "EXL3_SKIP_NGRAM"),
    ("exllamav3/modules/quant/exl3_lib/quantize.py", "torch.linalg.solve(A, b_.unsqueeze(-1))"),
]
ALLOWED_BITS = [float(x) for x in list(range(1, 9)) + [1.5, 2.5, 3.5]]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml(path: Path):
    try:
        import yaml
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"PyYAML required to parse recipe: {e}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def norm_bits(v) -> float:
    f = float(v)
    return int(f) if f.is_integer() else f


def valid_bits(v) -> bool:
    return any(abs(float(v) - a) < 1e-9 for a in ALLOWED_BITS)


def recipe_rules(recipe: dict):
    rules = recipe.get("tensors")
    if not isinstance(rules, dict) or not rules:
        raise ValueError("recipe must contain a non-empty 'tensors' mapping")
    out = []
    for pat, bits in rules.items():
        b = norm_bits(bits)
        if not valid_bits(b):
            raise ValueError(f"invalid bitrate {bits!r} for recipe pattern {pat!r}")
        out.append((str(pat), b))
    return out


def resolve_bits(rules, key: str):
    """Resolve top-to-bottom, later matching rule wins (exllamav3 recipe semantics)."""
    found = None
    for pat, bits in rules:
        if fnmatch(key, pat):
            found = bits
    return found


def bf16_summary(bf16_dir: Path):
    cfg_path = bf16_dir / "config.json"
    idx_path = bf16_dir / "model.safetensors.index.json"
    if not cfg_path.exists() or not idx_path.exists():
        raise ValueError(f"not a sharded HF/EXL3 BF16 input: missing config.json or model.safetensors.index.json in {bf16_dir}")
    cfg = json.loads(cfg_path.read_text())
    tc = cfg.get("text_config", cfg)
    num_layers = int(tc.get("num_hidden_layers", cfg.get("num_hidden_layers", 0)))
    num_experts = int(tc.get("num_experts", 0))
    idx = json.loads(idx_path.read_text())["weight_map"]
    layer_counts = {}
    for k in idx:
        m = re.match(r"model\.language_model\.layers\.(\d+)\.", k)
        if m:
            layer_counts[int(m.group(1))] = layer_counts.get(int(m.group(1)), 0) + 1
    return cfg, idx, num_layers, num_experts, layer_counts


def validate_plan(bf16_dir: Path, recipe_path: Path, head_bits, mtp_bits, vision_bits, embed_bits):
    cfg, idx, nl, ne, lc = bf16_summary(bf16_dir)
    if nl <= 0:
        raise ValueError("could not determine num_hidden_layers")
    missing = [i for i in range(nl) if lc.get(i, 0) == 0]
    if missing:
        raise ValueError(f"BF16 master is missing language layers: {missing[:8]}")
    recipe = load_yaml(recipe_path)
    rules = recipe_rules(recipe)
    if "target_bpw" not in recipe:
        raise ValueError("recipe must define target_bpw")
    sample_expert = resolve_bits(rules, "model.language_model.layers.0.mlp.experts.0.gate_proj")
    sample_dense = resolve_bits(rules, "model.language_model.layers.0.linear_attn.in_proj_qkv")
    if sample_expert is None or sample_dense is None:
        raise ValueError("recipe does not cover model.language_model dense/expert tensors")
    if ne and ne > 0:
        pats = {p for p, _ in rules}
        for i in range(nl):
            for s in (f"model.language_model.layers.{i}.mlp.experts.0.gate_proj",
                      f"model.language_model.layers.{i}.linear_attn.in_proj_qkv"):
                if resolve_bits(rules, s) is None:
                    raise ValueError(f"recipe does not cover layer {i} tensor {s}")
    for name, val in [("head_bits", head_bits), ("mtp_bits", mtp_bits), ("vision_bits", vision_bits), ("embed_bits", embed_bits)]:
        if val is not None and val != 16 and not valid_bits(val):
            raise ValueError(f"invalid {name}={val}")
    return {
        "num_layers": nl, "num_experts": ne,
        "bf16_tensors": len(idx),
        "recipe_schema": str(Path(recipe_path)),
        "recipe_sha256": sha256_file(recipe_path),
        "recipe_target_bpw": recipe.get("target_bpw"),
        "sample_dense_bits": sample_dense,
        "sample_expert_bits": sample_expert,
        "bf16_layers_present": len(lc),
        "has_root_tokenizer_json": (bf16_dir / "tokenizer.json").exists(),
        "has_tokenizer_compat": (bf16_dir / "tokenizer-compat" / "tokenizer.json").exists(),
    }


def prepare_conversion_input(bf16_dir: Path, work_dir: Path):
    """Return an input dir usable by convert.py. The public BF16 master keeps its
    tokenizer under tokenizer-compat/ while exllamav3 expects tokenizer.json at the
    root; build a symlink staging dir in work_dir when needed (master untouched)."""
    if (bf16_dir / "tokenizer.json").exists():
        return bf16_dir, False
    compat = bf16_dir / "tokenizer-compat"
    if not (compat / "tokenizer.json").exists():
        raise ValueError(f"input has no tokenizer.json nor tokenizer-compat/tokenizer.json: {bf16_dir}")
    stage = work_dir / "input_stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    for p in bf16_dir.iterdir():
        if p.name in ("tokenizer-compat", "tokenizer.json", "merges.txt", "vocab.json",
                      "tokenizer_config.json", "chat_template.jinja"):
            continue
        (stage / p.name).symlink_to(p.resolve())
    for name in ("tokenizer.json", "merges.txt", "vocab.json", "tokenizer_config.json", "chat_template.jinja"):
        src = compat / name
        if src.exists():
            (stage / name).symlink_to(src.resolve())
    return stage, True


def apply_exllamav3_patch(exllama_dir: Path, patch_path: Path):
    if not exllama_dir.exists():
        raise ValueError(f"exllamav3 directory not found: {exllama_dir}")
    patched = True
    for rel, marker in PATCH_MARKERS:
        p = exllama_dir / rel
        if not p.exists() or marker not in p.read_text(errors="ignore"):
            patched = False
            break
    if patched:
        return {"patched": False, "already_applied": True}
    if not patch_path.exists():
        raise ValueError(f"exllamav3 patch missing: {patch_path}")
    # Prefer git apply; fall back to patch(1).
    if (exllama_dir / ".git").exists():
        cmd = ["git", "-C", str(exllama_dir), "apply", "--check", str(patch_path)]
        r = subprocess.run(cmd, text=True, capture_output=True)
        if r.returncode == 0:
            subprocess.run(["git", "-C", str(exllama_dir), "apply", str(patch_path)], check=True)
            return {"patched": True, "already_applied": False, "method": "git apply", "patch_sha256": sha256_file(patch_path)}
    r = subprocess.run(["patch", "-p1", "-d", str(exllama_dir), "-i", str(patch_path)], text=True, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"failed to apply exllamav3 patch: {r.stdout}\n{r.stderr}")
    for rel, marker in PATCH_MARKERS:
        p = exllama_dir / rel
        if marker not in p.read_text(errors="ignore"):
            raise RuntimeError(f"patch applied but marker missing in {rel}")
    return {"patched": True, "already_applied": False, "method": "patch", "patch_sha256": sha256_file(patch_path)}


def parse_quant_manifest(out_dir: Path):
    p = out_dir / "quantization_config.json"
    if not p.exists():
        raise ValueError(f"missing {p}")
    qcfg = json.loads(p.read_text())
    ts = qcfg.get("tensor_storage", {})
    if not isinstance(ts, dict) or not ts:
        raise ValueError("quantization_config.json has no tensor_storage")
    return qcfg, ts


def validate_smoke_work(work_dir: Path):
    qdir = work_dir / "qtensors"
    if not qdir.is_dir():
        raise ValueError(f"smoke work dir has no qtensors/: {work_dir}")
    files = sorted(qdir.glob("*.safetensors"))
    if not files:
        raise ValueError("smoke work dir has no quantized qtensors files")
    info = {}
    trellis_total = 0
    try:
        from safetensors import safe_open
    except Exception:
        safe_open = None
    for f in files:
        nkeys = ntrellis = 0
        if safe_open is not None:
            with safe_open(str(f), framework="pt", device="cpu") as sf:
                keys = list(sf.keys())
                nkeys = len(keys)
                ntrellis = sum(1 for k in keys if k.endswith(".trellis"))
        info[f.name] = {"bytes": f.stat().st_size, "keys": nkeys, "trellis": ntrellis}
        trellis_total += ntrellis
    if safe_open is not None and trellis_total == 0:
        raise ValueError("smoke qtensors contain no EXL3 trellis tensors")
    return {"files": info, "trellis_total": trellis_total, "ok": True}


def validate_output(out_dir: Path, bf16_dir: Path, recipe_path: Path, head_bits, mtp_bits, vision_bits, embed_bits,
                    partial: bool = False):
    plan = validate_plan(bf16_dir, recipe_path, head_bits, mtp_bits, vision_bits, embed_bits)
    qcfg, ts = parse_quant_manifest(out_dir)
    if qcfg.get("quant_method") != "exl3":
        raise ValueError(f"quant_method is {qcfg.get('quant_method')!r}, expected exl3")
    rules = recipe_rules(load_yaml(recipe_path))
    nl = plan["num_layers"]; ne = plan["num_experts"]
    # collect EXL3 entries
    per_layer = {i: [] for i in range(nl)}
    for k, v in ts.items():
        if not isinstance(v, dict) or v.get("quant_format") != "exl3":
            continue
        m = re.match(r"model\.language_model\.layers\.(\d+)\.", k)
        if m:
            L = int(m.group(1))
            if L in per_layer:
                per_layer[L].append((k, v))
    layer_bits = {}
    dense_total = expert_total = 0
    for L in range(nl):
        ent = per_layer[L]
        if not ent:
            if partial:
                continue
            raise ValueError(f"output has no EXL3 entries for layer {L}")
        expert_entries = [(k, v) for k, v in ent if ".mlp.experts." in k]
        dense_entries = [(k, v) for k, v in ent if ".mlp.experts." not in k]
        # expert bitrate must match the recipe for that layer
        exp_key = f"model.language_model.layers.{L}.mlp.experts.0.gate_proj"
        exp_want = resolve_bits(rules, exp_key)
        if ne and exp_want is not None:
            if not partial and len(expert_entries) != ne * 3:
                raise ValueError(f"layer {L}: {len(expert_entries)} expert EXL3 entries, expected {ne*3}")
            for k, v in expert_entries:
                if abs(float(v.get("bits_per_weight", -1)) - float(exp_want)) > 1e-6:
                    raise ValueError(f"layer {L} expert {k}: bits {v.get('bits_per_weight')} != recipe {exp_want}")
        for k, v in dense_entries:
            # dense entries in the recipe are under model.language_model.*; map module key to a tensor key
            want = resolve_bits(rules, k + ".weight")
            if want is not None and abs(float(v.get("bits_per_weight", -1)) - float(want)) > 1e-6:
                raise ValueError(f"layer {L} dense {k}: bits {v.get('bits_per_weight')} != recipe {want}")
        layer_bits[L] = {
            "exl3": len(ent), "experts": len(expert_entries), "dense": len(dense_entries),
            "expert_bits": exp_want,
            "dense_bits": sorted({v.get("bits_per_weight") for _, v in dense_entries}),
        }
        dense_total += len(dense_entries); expert_total += len(expert_entries)
    if not partial:
        if len([L for L, v in layer_bits.items() if v["exl3"] > 0]) != nl:
            raise ValueError("not all language layers are present in output")
    # head
    head_entries = [(k, v) for k, v in ts.items() if k == "lm_head" or k.startswith("lm_head.")]
    head_info = None
    if head_entries:
        head_info = [(k, v.get("quant_format"), v.get("bits_per_weight")) for k, v in head_entries]
        if not partial and head_bits is not None and head_bits != 16:
            ex = [v for _, v in head_entries if v.get("quant_format") == "exl3"]
            if not ex:
                raise ValueError("lm_head present but not quantized to exl3")
            if abs(float(ex[0].get("bits_per_weight", -1)) - float(head_bits)) > 1e-6:
                raise ValueError(f"lm_head bits {ex[0].get('bits_per_weight')} != head_bits {head_bits}")
    # embedding table (EXL3 trellis after the recompile step)
    embed_info = None
    embed_e = ts.get("model.language_model.embed_tokens")
    if isinstance(embed_e, dict):
        st = embed_e.get("stored_tensors", {})
        has_trellis = any(str(k).endswith(".trellis") for k in st)
        embed_info = {"has_trellis": has_trellis, "stored_tensors": list(st)}
        if not partial and embed_bits is not None and embed_bits != 16 and not has_trellis:
            raise ValueError(f"embedding table is not quantized (expected embed_bits={embed_bits})")
    elif not partial and embed_bits not in (None, 16):
        raise ValueError("output is missing model.language_model.embed_tokens")
    # optional vision/mtp entries if the converter emitted them
    extra = {}
    for tag, pat, want in [("mtp", r"^mtp\.", mtp_bits), ("vision", r"model\.(visual|vision)", vision_bits)]:
        hit = [(k, v) for k, v in ts.items() if re.match(pat, k) and isinstance(v, dict) and v.get("quant_format") == "exl3"]
        if hit:
            bits_set = sorted({v.get("bits_per_weight") for _, v in hit})
            if want is not None and want != 16 and not partial:
                for k, v in hit:
                    if abs(float(v.get("bits_per_weight", -1)) - float(want)) > 1e-6:
                        raise ValueError(f"{tag} {k}: bits {v.get('bits_per_weight')} != {want}")
            extra[tag] = {"entries": len(hit), "bits": bits_set}
    # shards + index
    shards = sorted([p.name for p in out_dir.glob("*.safetensors")])
    if not shards:
        raise ValueError("output has no .safetensors shards")
    if not partial and not (out_dir / "model.safetensors.index.json").exists() and len(shards) > 1:
        raise ValueError("multi-shard output missing model.safetensors.index.json")
    report = {
        "out_dir": str(out_dir), "partial": partial,
        "quant_method": qcfg.get("quant_method"), "version": qcfg.get("version"),
        "bits_meta": {k: qcfg.get(k) for k in ("bits", "head_bits", "vision_bits", "mtp_bits")},
        "layers": layer_bits,
        "layers_present": len([L for L, v in layer_bits.items() if v["exl3"] > 0]),
        "expected_layers": nl,
        "expert_entries_total": expert_total,
        "dense_entries_total": dense_total,
        "head": head_info, "extra": extra, "embed": embed_info,
        "shards": shards,
        "shard_bytes": sum((out_dir / s).stat().st_size for s in shards),
        "tensor_storage_entries": len(ts),
        "ok": True,
    }
    if not partial and not head_entries:
        # head may be absent only if input had no lm_head; normally mandatory
        raise ValueError("output is missing lm_head")
    return report


def run(cmd, cwd=None, env=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=cwd, env=env, check=True)


def build_extension(exllama_dir: Path, jobs: int, arch: str):
    env = os.environ.copy()
    env.setdefault("CUDA_HOME", "/usr/local/cuda")
    env.setdefault("TORCH_CUDA_ARCH_LIST", arch)
    env["MAX_JOBS"] = str(jobs)
    env.setdefault("CUDAHOSTCXX", "g++")
    run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=exllama_dir, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--exllama-dir", type=Path, default=Path(os.environ.get("EXLLAMAV3_DIR", "exllamav3")))
    ap.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    ap.add_argument("--patch", type=Path, default=DEFAULT_PATCH)
    ap.add_argument("--devices", default="0")
    ap.add_argument("--target-bpw", type=float, default=None)
    ap.add_argument("--head-bits", type=float, default=4)
    ap.add_argument("--mtp-bits", type=float, default=3)
    ap.add_argument("--vision-bits", type=int, default=6)
    ap.add_argument("--embed-bits", type=int, default=6)
    ap.add_argument("--cal-rows", type=int, default=250)
    ap.add_argument("--cal-cols", type=int, default=2048)
    ap.add_argument("--checkpoint-interval", type=int, default=120)
    ap.add_argument("--max-module", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check-plan", action="store_true")
    ap.add_argument("--check-output", action="store_true")
    ap.add_argument("--check-smoke", action="store_true")
    ap.add_argument("--build-ext", action="store_true")
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--arch", default="12.1")
    ap.add_argument("--include-dir", default=None, help="extra C include dir (e.g. Python headers for Triton)")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--keep-preembed", action="store_true")
    a = ap.parse_args()

    plan = validate_plan(a.bf16_dir, a.recipe, a.head_bits, a.mtp_bits, a.vision_bits, a.embed_bits)
    if a.check_plan:
        print(json.dumps({"check_plan": "OK", **plan}, indent=2))
        return 0
    if a.check_output:
        if not a.out_dir:
            ap.error("--out-dir required with --check-output")
        rep = validate_output(a.out_dir, a.bf16_dir, a.recipe, a.head_bits, a.mtp_bits, a.vision_bits, a.embed_bits,
                              partial=bool(a.max_module))
        print(json.dumps({"check_output": "OK", **rep}, indent=2)[:20000])
        if a.report:
            a.report.write_text(json.dumps(rep, indent=2))
        return 0
    if a.check_smoke:
        if not a.work_dir:
            ap.error("--work-dir required with --check-smoke")
        rep = validate_smoke_work(a.work_dir)
        print(json.dumps({"check_smoke": "OK", **rep}, indent=2))
        if a.report:
            a.report.write_text(json.dumps(rep, indent=2))
        return 0
    if not a.out_dir or not a.work_dir:
        ap.error("--out-dir and --work-dir are required unless --check-plan/--check-output")

    patch_info = apply_exllamav3_patch(a.exllama_dir, a.patch)
    if a.build_ext:
        build_extension(a.exllama_dir, a.jobs, a.arch)

    env = os.environ.copy()
    env["EXL3_SKIP_NGRAM"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if a.include_dir:
        cp = env.get("CPATH", "")
        env["CPATH"] = a.include_dir + ((":" + cp) if cp else "")
    py = sys.executable
    conv_in, staged = prepare_conversion_input(a.bf16_dir, a.work_dir)
    recipe = load_yaml(a.recipe)
    target = a.target_bpw if a.target_bpw is not None else float(recipe.get("target_bpw", 3.0))
    cmd = [py, "-u", "convert.py", "-i", str(conv_in), "-o", str(a.out_dir), "-w", str(a.work_dir),
           "-b", str(target), "-rcp", str(a.recipe),
           "-hb", str(a.head_bits), "-mb", str(a.mtp_bits), "-vb", str(a.vision_bits),
           "-eb", "16", "-cr", str(a.cal_rows), "-cc", str(a.cal_cols),
           "-cpi", str(a.checkpoint_interval), "-d", str(a.devices)]
    if a.max_module is not None:
        cmd += ["--max_module", str(a.max_module)]
    if a.resume:
        cmd += ["-r"]
    state = {
        "pipeline": "qwen4_bf16_unified_v1",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": plan, "patch": patch_info,
        "bf16_dir": str(a.bf16_dir), "conversion_input_dir": str(conv_in),
        "input_staged": staged, "out_dir": str(a.out_dir), "work_dir": str(a.work_dir),
        "exllama_dir": str(a.exllama_dir),
        "options": {"devices": a.devices, "target_bpw": target, "head_bits": a.head_bits,
                    "mtp_bits": a.mtp_bits, "vision_bits": a.vision_bits, "embed_bits": a.embed_bits,
                    "cal_rows": a.cal_rows, "cal_cols": a.cal_cols, "max_module": a.max_module,
                    "resume": a.resume},
        "command": cmd,
    }
    a.work_dir.mkdir(parents=True, exist_ok=True)
    state_path = a.work_dir / "unified_pipeline_state.json"
    state_path.write_text(json.dumps(state, indent=2))
    run(cmd, cwd=a.exllama_dir, env=env)

    if a.max_module is not None:
        # --max_module exits before compile_model by design; verify the encoder
        # wrote calibration/quantization state in work_dir instead of final shards.
        files = sorted([str(p.relative_to(a.work_dir)) for p in a.work_dir.rglob("*") if p.is_file()])
        if not files:
            raise RuntimeError("smoke conversion produced no work_dir state")
        smoke_rep = validate_smoke_work(a.work_dir)
        state["smoke"] = {"max_module": a.max_module, "work_files": len(files),
                          "work_sample": files[:40], "validation": smoke_rep}
        state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        state_path.write_text(json.dumps(state, indent=2))
        if a.report:
            a.report.write_text(json.dumps({"smoke": True, "max_module": a.max_module, **smoke_rep}, indent=2))
        print(json.dumps({"done": True, "smoke": True, "max_module": a.max_module,
                          "work_files": len(files), "trellis_total": smoke_rep["trellis_total"],
                          "state": str(state_path)}, indent=2))
        return 0

    final_out = a.out_dir
    if a.embed_bits != 16 and a.max_module is None:
        tmp_out = Path(str(a.out_dir) + f"_eb{a.embed_bits}")
        if tmp_out.exists():
            shutil.rmtree(tmp_out)
        dev0 = str(a.devices).split(",")[0]
        run([py, "-u", "util/recompile.py", "-i", str(a.out_dir), "-o", str(tmp_out),
             "-eb", str(a.embed_bits), "-d", dev0], cwd=a.exllama_dir, env=env)
        pre = Path(str(a.out_dir) + ".preembed")
        if pre.exists():
            shutil.rmtree(pre)
        a.out_dir.rename(pre)
        tmp_out.rename(a.out_dir)
        if not a.keep_preembed:
            shutil.rmtree(pre)
        final_out = a.out_dir
    rep = validate_output(final_out, a.bf16_dir, a.recipe, a.head_bits, a.mtp_bits, a.vision_bits, a.embed_bits,
                          partial=bool(a.max_module))
    state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state["output_validation"] = rep
    state_path.write_text(json.dumps(state, indent=2))
    if a.report:
        a.report.write_text(json.dumps(rep, indent=2))
    print(json.dumps({"done": True, "out_dir": str(final_out), "layers_present": rep["layers_present"],
                      "expert_entries_total": rep["expert_entries_total"], "shards": len(rep["shards"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
