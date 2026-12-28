import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hx" / "exl3_pipeline"))
import build_unified as bu


class Exl3PipelineTests(unittest.TestCase):
    def _make_case(self, tmp: Path, out_bits_expert=2.5):
        bf = tmp / "bf16"
        bf.mkdir()
        cfg = {"text_config": {"num_hidden_layers": 2, "num_experts": 2}}
        (bf / "config.json").write_text(json.dumps(cfg))
        wm = {}
        for L in range(2):
            for suf in ["linear_attn.in_proj_qkv.weight", "mlp.experts.gate_up_proj",
                        "mlp.experts.down_proj", "mlp.shared_expert.gate_proj.weight"]:
                wm[f"model.language_model.layers.{L}.{suf}"] = "model-1.safetensors"
        wm["lm_head.weight"] = "model-1.safetensors"
        (bf / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
        recipe = tmp / "recipe.yaml"
        recipe.write_text(
            "target_bpw: 2.7\nhead_bits: 4\ntensors:\n"
            "  'model.language_model.*': 7\n"
            "  'model.language_model.layers.0.mlp.experts.*': 2.5\n"
            "  'model.language_model.layers.1.mlp.experts.*': 2.5\n")
        out = tmp / "out"
        out.mkdir()
        ts = {}
        for L in range(2):
            for e in range(2):
                for n in ("gate_proj", "up_proj", "down_proj"):
                    ts[f"model.language_model.layers.{L}.mlp.experts.{e}.{n}"] = {
                        "quant_format": "exl3", "bits_per_weight": out_bits_expert, "stored_tensors": {}}
            ts[f"model.language_model.layers.{L}.linear_attn.in_proj_qkv"] = {
                "quant_format": "exl3", "bits_per_weight": 7, "stored_tensors": {}}
            ts[f"model.language_model.layers.{L}.mlp.shared_expert.gate_proj"] = {
                "quant_format": "exl3", "bits_per_weight": 7, "stored_tensors": {}}
        ts["lm_head"] = {"quant_format": "exl3", "bits_per_weight": 4, "stored_tensors": {}}
        ts["model.language_model.embed_tokens"] = {
            "stored_tensors": {"model.language_model.embed_tokens.trellis": {},
                               "model.language_model.embed_tokens.signs": {}}}
        (out / "quantization_config.json").write_text(json.dumps(
            {"quant_method": "exl3", "version": "1.7.5", "bits": 3, "head_bits": 4,
             "vision_bits": 6, "mtp_bits": 3, "tensor_storage": ts}))
        (out / "model.safetensors").write_bytes(b"stub")
        return bf, recipe, out

    def test_check_plan_and_output(self):
        with tempfile.TemporaryDirectory() as d:
            bf, recipe, out = self._make_case(Path(d))
            plan = bu.validate_plan(bf, recipe, 4, 3, 6, 6)
            self.assertEqual(plan["num_layers"], 2)
            self.assertEqual(plan["sample_expert_bits"], 2.5)
            rep = bu.validate_output(out, bf, recipe, 4, 3, 6, 6)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["layers_present"], 2)
            self.assertEqual(rep["expert_entries_total"], 12)

    def test_bad_expert_bits_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            bf, recipe, out = self._make_case(Path(d), out_bits_expert=7)
            with self.assertRaises(ValueError):
                bu.validate_output(out, bf, recipe, 4, 3, 6, 6)

    def test_input_staging_uses_tokenizer_compat(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            bf = tmp / "bf16"
            compat = bf / "tokenizer-compat"
            compat.mkdir(parents=True)
            (bf / "config.json").write_text("{}")
            (compat / "tokenizer.json").write_text("{}")
            (compat / "merges.txt").write_text("m")
            work = tmp / "work"
            work.mkdir()
            stage, staged = bu.prepare_conversion_input(bf, work)
            self.assertTrue(staged)
            self.assertTrue((stage / "tokenizer.json").exists())
            self.assertTrue((stage / "config.json").is_symlink())

    def test_recipe_resolution_last_match_wins(self):
        rules = [("model.*", 7), ("model.language_model.layers.3.mlp.experts.*", 3)]
        self.assertEqual(bu.resolve_bits(rules, "model.language_model.layers.3.mlp.experts.0.gate_proj"), 3)
        self.assertEqual(bu.resolve_bits(rules, "model.language_model.layers.4.mlp.experts.0.gate_proj"), 7)


if __name__ == "__main__":
    unittest.main()
