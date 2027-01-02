import json
import pathlib
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


class Exl3Embeddings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = ROOT / "build"
        objs = [build / "checkpoint.o", build / "exl3_loader.o"]
        if not all(p.is_file() for p in objs):
            raise unittest.SkipTest("EXL3 object files are not built")
        cls.tmp = tempfile.TemporaryDirectory()
        d = pathlib.Path(cls.tmp.name)
        driver = d / "driver.cpp"
        driver.write_text('''#include "checkpoint.hpp"
#include <iostream>
int main(int argc, char **argv) {
  try { sq::Checkpoint cp(argv[1]); std::cout << "OK\\n"; }
  catch (const std::exception &e) { std::cout << e.what() << "\\n"; return 2; }
  return 0;
}
''')
        cls.exe = d / "driver"
        subprocess.run(["c++", "-std=c++20", "-I", str(ROOT / "src"), str(driver),
                        *(str(p) for p in objs), "-pthread", "-o", str(cls.exe)], check=True)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def fixture(self, case):
        d = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        tc = dict(model_type="qwen4_moe_text", hidden_size=2, num_hidden_layers=0,
                  num_attention_heads=1, num_key_value_heads=1, head_dim=2,
                  num_experts=1, num_experts_per_tok=1, moe_intermediate_size=2,
                  shared_expert_intermediate_size=2, vocab_size=2, rms_norm_eps=1e-5,
                  rope_parameters={"partial_rotary_factor": 1.0, "rope_theta": 10000.0},
                  linear_num_key_heads=1, linear_num_value_heads=1, linear_key_head_dim=2,
                  linear_value_head_dim=2, linear_conv_kernel_dim=2, hc_count=1, hc_lowrank=1,
                  indexer_n_heads=1, indexer_head_dim=2, indexer_budget=1,
                  indexer_compress_ratio=1, layer_types=[])
        (d / "config.json").write_text(json.dumps({"text_config": tc}))
        name, dtype, shape, raw = "model.language_model.embed_tokens.weight", "BF16", [2, 2], b"\0" * 8
        if case == "height": shape = [1, 2]
        if case == "width": shape = [2, 1]
        if case == "dtype": dtype = "F16"
        if case == "short": raw = raw[:-2]
        if case == "offsets":
            info = {"dtype": dtype, "shape": shape, "data_offsets": [0, len(raw) + 1]}
        else:
            info = {"dtype": dtype, "shape": shape, "data_offsets": [0, len(raw)]}
        hdr = json.dumps({name: info}, separators=(",", ":")).encode()
        if case == "odd" and len(hdr) % 2 == 0:
            hdr += b" "
        if case == "truncated":
            blob = struct.pack("<Q", 999) + hdr + raw
        else:
            blob = struct.pack("<Q", len(hdr)) + hdr + raw
        (d / "part.safetensors").write_bytes(blob)
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name: "part.safetensors"}}))
        return d

    def run_case(self, case):
        d = self.fixture(case)
        return subprocess.run([str(self.exe), str(d)], text=True, capture_output=True)

    def test_embedding_validation(self):
        for case in ("valid", "odd"):
            with self.subTest(case=case):
                r = self.run_case(case)
                self.assertEqual(r.returncode, 2)
                self.assertIn("EXL3 missing tensor: lm_head.trellis", r.stdout)
        for case in ("height", "width", "dtype", "short"):
            with self.subTest(case=case):
                r = self.run_case(case)
                self.assertEqual(r.returncode, 2)
                self.assertIn("plain embed_tokens.weight", r.stdout)
        for case, message in (("offsets", "data_offsets out of range"),
                              ("truncated", "header out of range")):
            with self.subTest(case=case):
                r = self.run_case(case)
                self.assertEqual(r.returncode, 2)
                self.assertIn(message, r.stdout)


if __name__ == "__main__":
    unittest.main()
