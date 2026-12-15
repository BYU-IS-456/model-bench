import base64
import http.client
import json
import re
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from helpers import ADMIN_TOKEN, Collector


def report(run_id="run-0001", model="qwen3:1.7b", machine_id="m1", correct=3):
    return {
        "format": 1, "script_version": "test", "run_id": run_id, "model": model,
        "machine": {"machine_id": machine_id, "os": "macOS 26.1", "cpu": "Apple M3", "threads": 8, "ram_gb": 16,
                    "gpu": "Apple Silicon (shares main memory)", "ollama_version": "0.40.16"},
        "settings": {"suite": "quick", "num_ctx": 8192},
        "rows": [{"when": "2027-01-05T10:00:00", "model": model, "suite": "quick", "test": "triage", "think": "off",
                  "correct": correct, "total": 8, "skipped": 0, "sec_median": 2.5, "sec_max": 4.0},
                 {"when": "2027-01-05T10:00:00", "model": model, "suite": "quick", "test": "speed", "think": "off",
                  "gen_tok_s": 31.5, "prompt_tok_s": 400.0, "gpu_percent": 100}],
        "items": [{"test": "triage", "think": "off", "item": "E-03", "correct": 1, "seconds": 2.1, "out_tokens": 90,
                   "got": "return/missing_receipt", "expected": "return/missing_receipt"}],
    }


class CollectorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.collector = Collector(Path(self.tmp.name)).__enter__()

    def tearDown(self):
        self.collector.__exit__()
        self.tmp.cleanup()

    def request(self, path, body=None, password=None, raw=None, headers=None):
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        request = urllib.request.Request(self.collector.url + path, data=data, headers=headers or {})
        if data is not None:
            request.add_header("Content-Type", "application/json")
        if password:
            request.add_header("Authorization", "Basic " + base64.b64encode(f"me:{password}".encode()).decode())
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read().decode()

    def test_stores_a_report_once(self):
        self.assertEqual(self.request("/api/reports", report())[0], 201)
        status, body = self.request("/api/reports", report())
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["duplicate"])
        self.assertEqual(len(self.collector.reports()), 1)

    def test_refuses_malformed_reports(self):
        bad = [
            report(run_id="x"),
            {**report(), "rows": []},
            {**report(), "rows": [{"nested": {"a": 1}}]},
            {**report(), "machine": "laptop"},
            {**report(), "machine": {**report()["machine"], "machine_id": 5}},  # the summary escapes it as text
            {**report(), "machine": {**report()["machine"], "machine_id": "<b>x</b>"}},
            {**report(), "items": [{"test": "notes", "think": "off", "got": "x" * 5000}]},
            {**report(), "rows": [{"test": "triage", "think": "off", "correct": "3", "total": 8}]},  # text, not a number
            {**report(), "rows": [{"test": "<script>", "think": "off"}]},
            {**report(), "rows": [{"think": "off", "correct": 3}]},  # no test
            {**report(), "rows": [{"test": "notes", "think": "off", "=cmd": 1}]},  # a field name a spreadsheet would run
            {**report(), "rows": [{"test": "triage", "think": "off", "correct": 10**300, "total": 1}]},  # too big to divide
            [1, 2, 3],
        ]
        for body in bad:
            self.assertEqual(self.request("/api/reports", body)[0], 400, body if not isinstance(body, dict) else body.keys())
        self.assertEqual(self.request("/api/reports", raw=b"{not json")[0], 400)
        nan = json.dumps(report()).replace('"sec_median": 2.5', '"sec_median": NaN').encode()
        self.assertEqual(self.request("/api/reports", raw=nan)[0], 400)
        # Too big: refused on its stated size, before any of it is read.
        conn = http.client.HTTPConnection(self.collector.url.split("//")[1])
        conn.putrequest("POST", "/api/reports")
        conn.putheader("Content-Length", "1000001")
        conn.endheaders()
        response = conn.getresponse()
        response.read()
        conn.close()
        self.assertEqual(response.status, 413)
        self.assertEqual(self.collector.reports(), [])

    def test_pages_need_the_password(self):
        for path in ("/summary", "/export/results.csv", "/export/items.csv"):
            self.assertEqual(self.request(path)[0], 401)
            self.assertEqual(self.request(path, password="wrong")[0], 401)
        self.assertEqual(self.request("/healthz"), (200, "ok"))
        status, page = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn("model_bench.py --student", page)  # the students' instructions

    def test_summary_counts_each_computer_once_per_model(self):
        self.request("/api/reports", report(run_id="run-0001", correct=2))
        self.request("/api/reports", report(run_id="run-0002", correct=6))  # same computer, run again
        self.request("/api/reports", report(run_id="run-0003", machine_id="m2", correct=8))
        status, page = self.request("/summary", password=ADMIN_TOKEN)
        self.assertEqual(status, 200)
        self.assertIn("2 computers", page)
        self.assertIn("31.5", page)  # the speed table
        self.assertIn("87.5%", page)  # median of 6/8 and 8/8; the first run (2/8) is replaced by the second

    def test_summary_ranks_the_lab_computer(self):
        def sent(machine_id, tok_s, model="qwen3:1.7b"):
            body = report(run_id=f"run-{machine_id}-{model.replace(':', '-').replace('.', '-')}",
                          machine_id=machine_id, model=model)
            body["rows"][1]["gen_tok_s"] = tok_s
            return body
        self.request("/api/reports", sent("lab-pc", 40.0))
        self.request("/api/reports", sent("lab-pc", 12.0, model="qwen3:8b"))
        self.request("/api/reports", sent("fast-laptop", 55.0))
        self.request("/api/reports", sent("fast-laptop", 15.0, model="qwen3:8b"))
        for n, tok_s in enumerate([20.0, 25.0, 30.0]):
            self.request("/api/reports", sent(f"slow-laptop-{n}", tok_s))  # too little memory for qwen3:8b
        page = self.request("/summary?lab=lab-pc", password=ADMIN_TOKEN)[1]
        rows = re.findall(r"<tr><td>(qwen3:[^<]+)</td><td></td><td>speed</td><td></td>((?:<td[^>]*>[^<]*</td>)+)</tr>", page)
        cells = {model: re.findall(r">([^<]*)<", rest)[::2] for model, rest in rows}
        # lab computer, faster, slower, didn't run, beats
        self.assertEqual(cells["qwen3:1.7b"], ["40.0 tok/s", "1", "3", "0", "75%"])
        self.assertEqual(cells["qwen3:8b"], ["12.0 tok/s", "1", "0", "3", "75%"])
        self.assertIn("<b>1 better, 3 worse</b>: the lab computer beats <b>75%</b>", page)
        # A chart for each model, the acceptable speed marked, and the slow computers counted.
        self.assertEqual(page.count('<svg class="strip"'), 4)  # speed and waits, for each of two models
        self.assertIn("acceptable: 10 tok/s", page)
        page = self.request("/summary?lab=lab-pc&ok=26", password=ADMIN_TOKEN)[1]
        self.assertIn("acceptable: 26 tok/s", page)
        self.assertIn("2 of the 4 other computers that ran it write slower than that line", page)
        self.assertIn("acceptable: 10 tok/s", self.request("/summary?lab=lab-pc&ok=nan", password=ADMIN_TOKEN)[1])
        # No lab computer chosen: just the picker.
        page = self.request("/summary?lab=", password=ADMIN_TOKEN)[1]
        self.assertIn("Pick the lab computer", page)
        self.assertNotIn("tok/s</td>", page)

    def test_charts_take_figures_a_log_scale_cannot(self):
        for n, (tok_s, wait) in enumerate([(0.0, 0.0), (-5.0, -1.0), (30.0, 2.5)]):
            body = report(run_id=f"run-zero-{n}", machine_id=f"m{n}")
            body["rows"][1]["gen_tok_s"], body["rows"][0]["sec_median"] = tok_s, wait
            self.assertEqual(self.request("/api/reports", body)[0], 201)
        for lab in ("m0", "m1", "m2"):
            status, page = self.request(f"/summary?lab={lab}", password=ADMIN_TOKEN)
            self.assertEqual(status, 200, lab)
            self.assertIn('<svg class="strip"', page)

    def test_machine_fields_cannot_overwrite_a_rows(self):
        sent = report()
        sent["machine"]["test"], sent["machine"]["suite"] = "bogus", 7
        self.request("/api/reports", sent)
        status, page = self.request("/summary", password=ADMIN_TOKEN)
        self.assertEqual(status, 200)
        self.assertNotIn("bogus", page)

    def test_exports_cannot_carry_spreadsheet_formulas(self):
        sent = report()
        sent["items"][0]["got"] = '=HYPERLINK("http://example.com","click")'
        self.request("/api/reports", sent)
        items = self.request("/export/items.csv", password=ADMIN_TOKEN)[1]
        self.assertIn("'=HYPERLINK", items)

    def test_exports(self):
        self.request("/api/reports", report())
        status, results = self.request("/export/results.csv", password=ADMIN_TOKEN)
        self.assertEqual(status, 200)
        lines = results.strip().splitlines()
        self.assertEqual(len(lines), 3)  # header, triage, speed
        self.assertTrue(lines[0].startswith("received_at,run_id,script_version,machine_id,os,cpu"))
        self.assertIn("Apple M3", lines[1])
        status, items = self.request("/export/items.csv", password=ADMIN_TOKEN)
        self.assertIn("return/missing_receipt", items)

    def test_rate_limit_uses_the_address_the_proxy_saw(self):
        self.collector.__exit__()
        self.collector = Collector(Path(self.tmp.name), max_per_hour=2).__enter__()
        # The client made up the first entry; the proxies added the other two.
        spoofed = {"X-Forwarded-For": "{}, 9.9.9.9, 192.168.2.5"}
        statuses = [self.request("/api/reports", report(run_id=f"run-000{n}"),
                                 headers={"X-Forwarded-For": spoofed["X-Forwarded-For"].format(f"8.8.8.{n}")})[0]
                    for n in range(3)]
        self.assertEqual(statuses, [201, 201, 429])
        other = self.request("/api/reports", report(run_id="run-0009"), headers={"X-Forwarded-For": "1.1.1.1"})
        self.assertEqual(other[0], 201)


if __name__ == "__main__":
    unittest.main()
