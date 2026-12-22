import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_llama import FakeLlama  # noqa: E402

from warmctx.cli import main  # noqa: E402


class DoctorProbeTests(unittest.TestCase):
    def _run_doctor(self, fake, tmp, *extra):
        cache = Path(tmp) / "cache"
        engine = Path(tmp) / "engine"
        out = io.StringIO()
        argv = [
            "doctor",
            "--upstream",
            fake.url,
            "--cache-dir",
            str(cache),
            "--engine-cache-dir",
            str(engine),
            *extra,
        ]
        with contextlib.redirect_stdout(out):
            code = main(argv)
        return code, out.getvalue()

    def test_restore_probe_verified_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "engine"
            with FakeLlama(slots=1, storage_dir=engine) as fake:
                code, text = self._run_doctor(fake, tmp)
                self.assertEqual(code, 0, text)
                self.assertIn("restore probe verified on slot 0", text)
                self.assertIn("reused", text)
                self.assertEqual(fake.slots[0].tokens, [])
                self.assertEqual(list(engine.glob("wc-doctor-*.bin")), [])
                slot_calls = [path for method, path in fake.calls if path.startswith("/slots/")]
                self.assertGreaterEqual(slot_calls.count("/slots/0"), 3)

    def test_restore_probe_reports_ineffective_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "engine"
            with FakeLlama(slots=1, storage_dir=engine, restore_mode="silent_miss") as fake:
                code, text = self._run_doctor(fake, tmp)
                self.assertEqual(code, 0, text)
                self.assertIn("restore probe ineffective on slot 0", text)
                self.assertIn("cache_n=0", text)
                self.assertIn("hybrid/SWA", text)
                self.assertEqual(list(engine.glob("wc-doctor-*.bin")), [])

    def test_restore_probe_skips_busy_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "engine"
            with FakeLlama(slots=1, storage_dir=engine) as fake:
                fake.slots[0].processing = True
                code, text = self._run_doctor(fake, tmp)
                self.assertEqual(code, 0, text)
                self.assertIn("restore probe skipped: no idle slot available", text)
                slot_calls = [path for method, path in fake.calls if path.startswith("/slots/")]
                self.assertEqual(slot_calls.count("/slots/0"), 0)

    def test_restore_probe_fails_when_save_path_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_storage = Path(tmp) / "other-engine"
            with FakeLlama(slots=1, storage_dir=fake_storage) as fake:
                code, text = self._run_doctor(fake, tmp)
                self.assertEqual(code, 1, text)
                self.assertIn("restore probe:", text)
                self.assertIn("missing from", text)

    def test_no_probe_restore_skips_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "engine"
            with FakeLlama(slots=1, storage_dir=engine) as fake:
                code, text = self._run_doctor(fake, tmp, "--no-probe-restore")
                self.assertEqual(code, 0, text)
                self.assertNotIn("restore probe", text)
                slot_calls = [path for method, path in fake.calls if path.startswith("/slots/")]
                self.assertEqual(slot_calls.count("/slots/0"), 0)


if __name__ == "__main__":
    unittest.main()
