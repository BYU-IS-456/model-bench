import contextlib
import csv
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fake_ollama import FakeOllama
from helpers import Collector

import model_bench


class ScriptTest(unittest.TestCase):
    """Runs model_bench.main() against a fake Ollama and a real collector, in a throwaway folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cwd = os.getcwd()
        os.chdir(self.dir)
        model_bench.ITEMS.clear()
        state = self.dir / "state"
        self.patches = [
            mock.patch.object(model_bench, "STATE_DIR", state),
            mock.patch.object(model_bench, "UNSENT", state / "unsent.jsonl"),
            mock.patch.object(model_bench, "ram_gb", lambda: 16),
            mock.patch.object(model_bench, "gpu_name", lambda: ""),
            mock.patch.object(model_bench, "CLASS_MODELS", [("qwen3:1.7b", 1.4), ("qwen3:4b", 2.5),
                                                             ("qwen3:8b", 5.2), ("huge:70b", 40.0)]),
            mock.patch("time.sleep", lambda s: None),  # the speed test waits a second after unloading
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def run_script(self, *argv, ollama, report_url=None):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["model_bench.py", "--host", ollama.url, *argv]), \
                mock.patch.object(model_bench, "REPORT_URL", report_url or "http://127.0.0.1:9/nowhere"), \
                contextlib.redirect_stdout(out):
            model_bench.main()
        return out.getvalue()

    def read_csv(self, name):
        with open(self.dir / name, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_quick_run_uses_the_short_sets(self):
        with FakeOllama() as ollama:
            self.run_script("qwen3:1.7b", "--think", "off", ollama=ollama)
        rows = {r["test"]: r for r in self.read_csv("bench_results.csv")}
        self.assertEqual(rows["triage"]["total"], str(len(model_bench.QUICK_EXPENSES)))
        self.assertEqual(rows["notes"]["total"], str(len(model_bench.QUICK_NOTES)))
        self.assertEqual(rows["agent"]["total"], str(len(model_bench.QUICK_QUESTIONS)))
        self.assertEqual(rows["triage"]["suite"], "quick")
        self.assertEqual(rows["triage"]["ram_gb"], "16")
        # The fake approves everything: right on the three cases that should be approved.
        self.assertEqual(rows["triage"]["correct"], "2")

    def test_full_run_uses_every_item(self):
        with FakeOllama() as ollama:
            self.run_script("qwen3:1.7b", "--think", "off", "--full", "--tests", "triage,notes", ollama=ollama)
        rows = {r["test"]: r for r in self.read_csv("bench_results.csv")}
        self.assertEqual(rows["triage"]["total"], "20")
        self.assertEqual(rows["notes"]["total"], "10")

    def test_out_of_time_items_are_skipped_not_wrong(self):
        with FakeOllama(delay=0.3) as ollama:
            output = self.run_script("qwen3:1.7b", "--think", "off", "--tests", "triage", "--budget", "0.5", ollama=ollama)
        row = self.read_csv("bench_results.csv")[0]
        answered, skipped = int(row["total"]), int(row["skipped"])
        self.assertEqual(answered + skipped, len(model_bench.QUICK_EXPENSES))
        self.assertTrue(1 <= answered <= 3, answered)
        items = self.read_csv("bench_results_items.csv")
        self.assertEqual(sum(1 for i in items if i["correct"] == ""), skipped)
        self.assertIn("skipped", output)

    def test_student_run_downloads_measures_removes_and_sends(self):
        with tempfile.TemporaryDirectory() as db, Collector(Path(db)) as server, \
                FakeOllama(installed={"qwen3:1.7b"}, tok_s={"qwen3:4b": 3}) as ollama:
            output = self.run_script("--student", ollama=ollama, report_url=server.url + "/api/reports")
            reports = server.reports()
        # huge:70b doesn't fit in 16 GB; qwen3:4b was too slow, so qwen3:8b isn't tried.
        self.assertIn("skipping huge:70b", output)
        self.assertIn("Skipping qwen3:8b", output)
        self.assertEqual([r["model"] for r in reports], ["qwen3:1.7b", "qwen3:4b"])
        self.assertEqual(ollama.pulled, ["qwen3:4b"])
        self.assertEqual(ollama.deleted, ["qwen3:4b"])  # the model the student already had is kept
        report = reports[0]
        self.assertEqual(len({r["run_id"] for r in reports}), 1)
        self.assertNotIn("machine", report["rows"][0])  # the computer's name stays on the computer
        self.assertEqual(report["machine"]["ram_gb"], 16)
        self.assertEqual(len(report["machine"]["machine_id"]), 32)
        thinking = {(r["test"], r["think"]) for r in report["rows"]}
        self.assertIn(("triage", "on"), thinking)
        self.assertIn(("triage", "off"), thinking)
        self.assertTrue(report["items"])
        # qwen3:4b's speed test showed it too slow, so its other tests are recorded as skipped, not run.
        slow = {(r["test"], r["think"]): r for r in reports[1]["rows"]}
        self.assertEqual(slow[("triage", "on")]["total"], 0)
        self.assertEqual(slow[("triage", "on")]["skipped"], len(model_bench.QUICK_EXPENSES))
        self.assertEqual(slow[("agent", "off")]["skipped"], len(model_bench.QUICK_QUESTIONS))
        self.assertEqual(reports[1]["items"], [])

    def test_unsent_results_are_kept_and_sent_later(self):
        with FakeOllama() as ollama:
            output = self.run_script("qwen3:1.7b", "--think", "off", "--tests", "notes", "--submit", ollama=ollama)
        self.assertIn("could not send", output)
        self.assertEqual(len(model_bench.UNSENT.read_text().splitlines()), 1)
        with tempfile.TemporaryDirectory() as db, Collector(Path(db)) as server, FakeOllama() as ollama:
            output = self.run_script("qwen3:1.7b", "--think", "off", "--tests", "notes", "--submit", ollama=ollama,
                                     report_url=server.url + "/api/reports")
            self.assertEqual(len(server.reports()), 2)
        self.assertIn("Sent 1 saved result", output)
        self.assertEqual(model_bench.UNSENT.read_text(), "")

    def test_a_machine_keeps_its_id(self):
        self.assertEqual(model_bench.machine_id(), model_bench.machine_id())


class HardwareTest(unittest.TestCase):
    """On whatever computer runs the tests: finding the hardware must never fail, only come back empty."""

    def test_finds_what_it_can(self):
        memory = model_bench.ram_gb()
        self.assertTrue(memory is None or memory > 0, memory)
        for value in (model_bench.cpu_name(), model_bench.gpu_name(), model_bench.os_name()):
            self.assertIsInstance(value, str)
        self.assertTrue(model_bench.os_name())


class FitsTest(unittest.TestCase):
    def test_memory(self):
        self.assertEqual(model_bench.fits("a", 1.4, 8), "")
        self.assertEqual(model_bench.fits("a", 2.5, 8), "")
        self.assertIn("memory", model_bench.fits("a", 5.2, 8))
        self.assertEqual(model_bench.fits("a", 5.2, 16), "")
        self.assertEqual(model_bench.fits("a", 1.4, None), "")  # unknown memory: let it try


if __name__ == "__main__":
    unittest.main()
