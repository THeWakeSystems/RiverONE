"""Exercise the launcher and real validator without loading a model."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class LauncherTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "test data"
        self.data.mkdir()
        for name in ("run_pv_tuning.sh", "validate_qcaleval.py"):
            shutil.copy(Path(__file__).with_name(name), self.root)
        (self.root / "train_pv_tuning.py").write_text(
            'import json, sys\nprint(json.dumps(sys.argv[1:]))\n'
        )
        row = {
            "image": "a.ppm",
            "conversations": [
                {"role": "user", "content": "<image> What color?"},
                {"role": "assistant", "content": "Red"},
            ],
        }
        for mode in ("zs", "icl"):
            (self.data / f"qcaleval_{mode}_sft.jsonl").write_text(json.dumps(row) + "\n")

    def launch(self, **options):
        return subprocess.run(
            ["bash", "run_pv_tuning.sh"],
            cwd=self.root,
            env={"PATH": os.environ["PATH"], "DATA_DIR": str(self.data), **options},
            text=True,
            capture_output=True,
        )

    def test_defaults(self):
        (self.data / "a.ppm").write_text("P3\n1 1\n255\n255 0 0\n")
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout.splitlines()[-1])
        self.assertIn("--gradient_checkpointing", args)
        self.assertEqual(args[args.index("--data_dir") + 1], str(self.data))
        self.assertNotIn("--allow_missing_images", args)
        self.assertNotIn("--dry_run_steps", args)
        self.assertNotIn("--max_quantized_layers", args)

    def test_smoke_run(self):
        result = self.launch(
            ALLOW_MISSING_IMAGES="1",
            UPDATE_NON_QUANTIZED="1",
            DRY_RUN_STEPS="10",
            MAX_QUANTIZED_LAYERS="4",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(args.count("--allow_missing_images"), 1)
        self.assertIn("--update_non_quantized_parameters", args)
        self.assertEqual(args[args.index("--dry_run_steps") + 1], "10")
        self.assertEqual(args[args.index("--max_quantized_layers") + 1], "4")

    def test_no_optional_flags(self):
        (self.data / "a.ppm").write_text("P3\n1 1\n255\n255 0 0\n")
        result = self.launch(GRADIENT_CHECKPOINTING="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout.splitlines()[-1])
        self.assertIn("--model_dir", args)
        self.assertNotIn("--gradient_checkpointing", args)

    def test_validation_failure_stops_launch(self):
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing image files found", result.stderr)
        self.assertNotIn("--model_dir", result.stdout)


if __name__ == "__main__":
    unittest.main()
