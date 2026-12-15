"""Collects the reports model_bench.py sends with --submit or --student.

    POST /api/reports        one model's results from one run (JSON, from the script)
    GET  /healthz            "ok"
    GET  /summary            results by model, test and thinking setting   (password)
    GET  /export/results.csv one row per report and test                  (password)
    GET  /export/items.csv   one row per report and case, note or question (password)

The password pages use HTTP basic auth: any user name, ADMIN_TOKEN as the
password. Reports are stored whole, as JSON, in SQLite, so a new column in the
script needs no change here. Nothing about the sender's address is stored.

Settings, from the environment:

    ADMIN_TOKEN   password for the pages above; without it they are closed
    DB_PATH       SQLite file (default: /data/reports.db)
    PORT          (default: 8000)
    LAB_MACHINE_ID  the lab computer's machine_id: /summary says how many other
                  computers beat it. /summary?lab=<machine_id> picks another.
    ACCEPTABLE_TOK_S  the writing speed the charts mark as fast enough for a lab
                  (default: 10). /summary?ok=<tok/s> tries another.
    MAX_PER_HOUR  reports one address may send in an hour (default: 120)

Only the Python standard library is used.
"""

import base64
import csv
import hmac
import html
import io
import ipaddress
import json
import math
import os
import re
import sqlite3
import statistics
import threading
import zlib
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

DB_PATH = os.environ.get("DB_PATH", "/data/reports.db")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
PORT = int(os.environ.get("PORT", "8000"))
MAX_PER_HOUR = int(os.environ.get("MAX_PER_HOUR", "120"))
LAB_MACHINE_ID = os.environ.get("LAB_MACHINE_ID", "")
ACCEPTABLE_TOK_S = float(os.environ.get("ACCEPTABLE_TOK_S", "10"))
MAX_BODY = 1_000_000
REPO = "https://github.com/BYU-IS-456/model-bench"
ALL_TESTS = ["speed", "triage", "notes", "agent"]

MACHINE_FIELDS = ["machine_id", "os", "cpu", "threads", "ram_gb", "gpu", "ollama_version"]
RESULT_FIELDS = ["parameters", "quantization", "gpu_percent", "memory_gb", "num_ctx", "suite", "test", "think",
                 "correct", "total", "skipped", "invalid", "errors", "sec_median", "sec_max", "out_tokens_avg",
                 "model_calls_avg", "tool_calls_avg", "load_s", "ttft_s", "gen_tok_s", "prompt_tok_s",
                 "long_prompt_tokens", "long_prompt_s"]
ITEM_FIELDS = ["test", "think", "item", "correct", "seconds", "out_tokens", "got", "expected"]
REPORT_FIELDS = ["received_at", "run_id", "script_version", *MACHINE_FIELDS, "model"]


# --- Storage ------------------------------------------------------------------


@contextmanager
def database():
    """A connection that commits on success and is always closed."""
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db() -> None:
    with database() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY,
                received_at TEXT NOT NULL,
                run_id TEXT NOT NULL,
                model TEXT NOT NULL,
                machine_id TEXT,
                payload TEXT NOT NULL,
                UNIQUE (run_id, model)
            )""")


def save(report: dict) -> bool:
    """Store a report. False if this run already sent this model (a retry)."""
    with database() as conn:
        cursor = conn.execute(
            "INSERT OR IGNORE INTO reports (received_at, run_id, model, machine_id, payload) VALUES (?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), report["run_id"], report["model"],
             report["machine"].get("machine_id"), json.dumps(report)))
        return cursor.rowcount == 1


def computer(report: dict) -> str:
    """Which computer sent a report: its machine_id, or the run's id if it had none."""
    return str(report["machine"].get("machine_id") or report["run_id"])


def load_reports(latest_only=False) -> list:
    """Every report, oldest first. latest_only keeps one per computer and model, so reruns don't count twice."""
    with database() as conn:
        rows = conn.execute("SELECT received_at, payload FROM reports ORDER BY id").fetchall()
    reports = []
    for row in rows:
        report = json.loads(row["payload"])
        report["received_at"] = row["received_at"]
        reports.append(report)
    if latest_only:
        latest = {}
        for report in reports:
            latest[(computer(report), report["model"])] = report
        reports = list(latest.values())
    return reports


# --- Checking what arrives ----------------------------------------------------

SCALAR = (str, int, float, bool, type(None))


NUMBERS = {"correct", "total", "skipped", "invalid", "errors", "sec_median", "sec_max", "out_tokens_avg",
           "model_calls_avg", "tool_calls_avg", "memory_gb", "gpu_percent", "num_ctx", "load_s", "ttft_s", "gen_tok_s",
           "prompt_tok_s", "long_prompt_tokens", "long_prompt_s", "seconds", "out_tokens", "ram_gb", "threads"}
CHOICES = {"test": set(ALL_TESTS), "think": {"off", "on", "n/a"}, "suite": {"quick", "full", None}}


def flat(value, max_keys=60, choices=True) -> bool:
    """A dict of field names to plain values: what every part of a report is.

    Fields the summary does arithmetic on must be numbers, and fields it groups
    by must be one of the values the script sends, so no report can break it.
    """
    if not isinstance(value, dict) or len(value) > max_keys:
        return False
    for key, v in value.items():
        if not isinstance(key, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", key):
            return False
        if not isinstance(v, SCALAR) or (isinstance(v, str) and len(v) > 2000):
            return False
        if key in NUMBERS and v is not None and not reasonable_number(v):
            return False
        if choices and key in CHOICES and v not in CHOICES[key]:
            return False
    return True


def reasonable_number(v) -> bool:
    """A finite number of a size the script could send, so arithmetic on it can't fail."""
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v) and abs(v) <= 1e9)


def reject_constant(name):
    raise ValueError(f"{name} is not allowed")


def has(row: dict, *keys) -> bool:
    return all(row.get(k) is not None for k in keys)


def problem(report) -> str:
    """What's wrong with a report, or "" if nothing."""
    if not isinstance(report, dict):
        return "expected a JSON object"
    if not isinstance(report.get("run_id"), str) or not re.fullmatch(r"[A-Za-z0-9-]{8,64}", report["run_id"]):
        return "run_id: expected 8 to 64 letters, digits or dashes"
    if not isinstance(report.get("model"), str) or not 0 < len(report["model"]) <= 200:
        return "model: expected a model name"
    if not flat(report.get("machine"), choices=False):
        return "machine: expected an object of plain values"
    if not (report["machine"].get("machine_id") is None
            or isinstance(report["machine"]["machine_id"], str)
            and re.fullmatch(r"[A-Za-z0-9-]{1,64}", report["machine"]["machine_id"])):
        return "machine_id: expected up to 64 letters, digits or dashes"
    if "settings" in report and not flat(report["settings"], choices=False):
        return "settings: expected an object of plain values"
    rows, items = report.get("rows"), report.get("items", [])
    if (not isinstance(rows, list) or not 0 < len(rows) <= 50
            or not all(flat(r) and has(r, "test", "think") for r in rows)):
        return "rows: expected 1 to 50 results, each with a known test and thinking setting"
    if (not isinstance(items, list) or len(items) > 1000
            or not all(flat(i) and has(i, "test", "think") for i in items)):
        return "items: expected up to 1,000 items, each with a known test and thinking setting"
    return ""


class RateLimit:
    """At most `limit` requests an hour from one address, kept in memory only."""

    def __init__(self, limit: int):
        self.limit = limit
        self.seen = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            times = self.seen[key]
            while times and now - times[0] > 3600:
                times.popleft()
            if len(times) >= self.limit:
                return False
            times.append(now)
            if len(self.seen) > 10000:  # forget quiet addresses so memory stays small
                for k in [k for k, v in self.seen.items() if not v]:
                    del self.seen[k]
            return True


LIMIT = RateLimit(MAX_PER_HOUR)


def client_address(handler) -> str:
    """The sender's public address: the last X-Forwarded-For entry that isn't a private one.

    Requests reach us through Nginx Proxy Manager and Traefik, and each adds the
    address it saw to the end of the list. Entries further left come from the
    client and could be made up.
    """
    hops = [h.strip() for h in handler.headers.get("X-Forwarded-For", "").split(",") if h.strip()]
    for hop in reversed(hops):
        try:
            if ipaddress.ip_address(hop).is_global:
                return hop
        except ValueError:
            continue
    return handler.client_address[0]


# --- Reading the results ------------------------------------------------------


def results_table(reports) -> list:
    rows = []
    for report in reports:
        for row in report["rows"]:
            machine = {k: report["machine"].get(k) for k in MACHINE_FIELDS}
            rows.append({**row, **machine, "received_at": report["received_at"], "run_id": report["run_id"],
                         "script_version": report.get("script_version"), "model": report["model"]})
    return rows


def items_table(reports) -> list:
    rows = []
    for report in reports:
        for item in report.get("items", []):
            rows.append({**item, "received_at": report["received_at"], "run_id": report["run_id"],
                         "script_version": report.get("script_version"),
                         "machine_id": report["machine"].get("machine_id"), "model": report["model"]})
    return rows


def spreadsheet_safe(value):
    """Text a spreadsheet would run as a formula (=, +, -, @ first) gets a leading quote, so it shows as text.

    Models' answers end up in these files, and so could anything a sender makes up.
    """
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def to_csv(rows: list, columns: list) -> bytes:
    extra = sorted({k for row in rows for k in row} - set(columns))  # fields added to the script later
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=columns + extra, extrasaction="ignore")
    writer.writeheader()
    writer.writerows({k: spreadsheet_safe(v) for k, v in row.items()} for row in rows)
    return out.getvalue().encode("utf-8")


def median(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.median(values), 1) if values else None


def percentile(values, share):
    values = sorted(v for v in values if isinstance(v, (int, float)))
    return round(values[min(len(values) - 1, int(share * len(values)))], 1) if values else None


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def table(headers: list, rows: list, numeric_from: int) -> str:
    """An HTML table. Columns from numeric_from on are right-aligned numbers."""
    def row_html(cells, tag):
        return "<tr>" + "".join(
            f'<{tag}{" class=n" if i >= numeric_from else ""}>{html.escape("" if v is None else str(v))}</{tag}>'
            for i, v in enumerate(cells)) + "</tr>"
    return (f"<table><thead>{row_html(headers, 'th')}</thead><tbody>"
            + "".join(row_html(r, "td") for r in rows) + "</tbody></table>")


def machine_name(machine: dict) -> str:
    parts = [machine.get("os"), machine.get("cpu"),
             None if machine.get("ram_gb") is None else f"{machine['ram_gb']} GB", machine.get("gpu")]
    return " · ".join(str(p) for p in parts if p)


def standing(lab, others: list) -> tuple:
    """How many of the others beat the lab's figure, how many it beats, and how many didn't run it.

    Figures are sort keys, smaller is better; None is a computer without the result.
    The last value is the share of the others the lab beats, ties counting half.
    """
    better = sum(1 for v in others if v is not None and v < lab)
    worse = sum(1 for v in others if v is not None and v > lab)
    missing = sum(1 for v in others if v is None)
    tied = len(others) - better - worse - missing
    share = round(100 * (worse + missing + tied / 2) / len(others)) if others else None
    return better, worse, missing, share


LAB_COLOR, OTHER_COLOR = "#257de0", "#8f8f8f"  # emphasis: the lab computer in blue, the rest gray


def log_ticks(lo: float, hi: float) -> list:
    """1, 2, 5, 10, 20, ... between lo and hi."""
    return [m * 10 ** k for k in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1)
            for m in (1, 2, 5) if lo <= m * 10 ** k <= hi]


def strip_chart(rows: list, domain: tuple, speed: bool, machines: dict, lab_id: str, threshold=None) -> str:
    """One strip per row: a gray dot for each other computer, a blue mark for the lab's. Faster is to the right.

    rows are (label, {computer: figure}, beats) with figures the sort keys lab_section uses: -tok/s for
    speed, (ran out of time, seconds) for waits. A computer that ran out of time is drawn in a band at
    the left, slower than any wait, which is how it's counted. threshold, for speed, draws the
    acceptable writing speed as a dashed line.
    """
    width, label_w, right_w, row_h = 760, 170, 86, 28
    top = 20 if threshold else 6
    x0, x1 = label_w, width - right_w
    band = 0 if speed else 70
    lo, hi = math.log(domain[0]), math.log(domain[1])

    def along(value):  # 0 at the slow end of the scale, 1 at the fast end; zero or less is off the scale
        t = (math.log(max(value, 1e-9)) - lo) / (hi - lo) if hi > lo else 0.5
        return min(1.0, max(0.0, t if speed else 1 - t))

    def x_of(figure):
        if speed:
            return x0 + along(-figure) * (x1 - x0)
        out_of_time, wait = figure
        if not out_of_time:
            return x0 + band + along(wait) * (x1 - x0 - band)
        return x0 + 8 if wait == math.inf else x0 + 8 + along(wait) * (band - 22)

    def shown(figure):
        if speed:
            return f"{-figure:g} tok/s"
        out_of_time, wait = figure
        return "out of time" if wait == math.inf else f"{wait:g} s" + (", some out of time" if out_of_time else "")

    plot_h = len(rows) * row_h
    height = top + plot_h + 40
    ticks = log_ticks(*domain)
    parts = [f'<svg class="strip" viewBox="0 0 {width} {height}" width="{width}" role="img" '
             f'aria-label="{"writing speed" if speed else "waits"} by computer; the table below has every value">']
    if band:
        parts.append(f'<rect x="{x0}" y="{top}" width="{band - 6}" height="{plot_h}" fill="#f4f4f4"/>'
                     f'<text x="{x0 + (band - 6) / 2}" y="{top + plot_h + 16}" text-anchor="middle" class="tick">'
                     f'out of time</text>')
    for tick in ticks:
        x = x_of(-tick if speed else (0, tick))
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + plot_h}" stroke="#e7e7e7"/>'
                     f'<text x="{x:.1f}" y="{top + plot_h + 16}" text-anchor="middle" class="tick">{tick:g}</text>')
    if threshold:
        x = x_of(-threshold)
        parts.append(f'<g><title>Acceptable: {threshold:g} tok/s</title>'
                     f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 14}" y2="{top + plot_h}" stroke="#666" '
                     f'stroke-width="1.5" stroke-dasharray="6 4"/>'
                     f'<text x="{x + 5:.1f}" y="{top - 5}" class="tick">acceptable: {threshold:g} tok/s</text></g>')
    parts.append(f'<line x1="{x0}" x2="{x1}" y1="{top + plot_h}" y2="{top + plot_h}" stroke="#c2c2c2"/>'
                 f'<text x="{x1}" y="{top + plot_h + 34}" text-anchor="end" class="tick">'
                 f'{"tokens written per second" if speed else "median seconds per item"}, log scale · faster →</text>')
    for n, (label, figures, beats) in enumerate(rows):
        y = top + n * row_h + row_h / 2
        parts.append(f'<text x="0" y="{y + 4}" class="label">{html.escape(label)}</text>')
        for mid, figure in figures.items():
            if mid == lab_id:
                continue
            jitter = zlib.crc32(mid.encode()) % 11 - 5  # so computers with the same figure don't hide each other
            x = x_of(figure)
            parts.append(f'<g><title>{html.escape(machine_name(machines.get(mid, {})) or mid)}: {html.escape(shown(figure))}</title>'
                         f'<circle cx="{x:.1f}" cy="{y + jitter}" r="12" fill="transparent"/>'
                         f'<circle cx="{x:.1f}" cy="{y + jitter}" r="4.5" fill="{OTHER_COLOR}" fill-opacity=".8" '
                         f'stroke="#fff" stroke-width="1.5"/></g>')
        if lab_id in figures:
            x = x_of(figures[lab_id])
            parts.append(f'<g><title>Lab computer: {html.escape(shown(figures[lab_id]))}</title>'
                         f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y - 11}" y2="{y + 11}" stroke="{LAB_COLOR}" stroke-width="2"/>'
                         f'<circle cx="{x:.1f}" cy="{y}" r="6" fill="{LAB_COLOR}" stroke="#fff" stroke-width="2"/></g>')
        if beats is not None:
            parts.append(f'<text x="{x1 + 14}" y="{y + 4}" class="label">beats {beats}%</text>')
    parts.append("</svg>")
    return "".join(parts)


def lab_charts(lab: dict, figures: dict, machines: dict, lab_id: str, beats: dict, threshold: float) -> str:
    """A chart for each model the lab computer ran, all on the same two scales."""
    # The scales come from positive figures only: a log scale has no place for zero (a 0.0 s median wait,
    # rounded) or less. strip_chart draws those at the end of the scale.
    speeds = [-f[key] for f in figures.values() for key in f if key[2] == "speed" and -f[key] > 0] + [threshold]
    waits = [f[key][1] for f in figures.values() for key in f
             if key[2] != "speed" and 0 < f[key][1] != math.inf]
    pad = 1.25
    speed_domain = (min(speeds) / pad, max(speeds) * pad) if speeds else None
    wait_domain = (min(waits) / pad, max(waits) * pad) if waits else None
    by_model = defaultdict(list)
    for key in lab:
        by_model[key[0]].append(key)
    out = [f'<p class="legend"><svg width="14" height="14"><circle cx="7" cy="7" r="6" fill="{LAB_COLOR}"/></svg> lab computer '
           f'<svg width="14" height="14"><circle cx="7" cy="7" r="4.5" fill="{OTHER_COLOR}"/></svg> another computer, '
           f'one dot each (hover for which). <b>beats</b> is the share of the others the lab computer does better than.</p>']
    for model, keys in by_model.items():
        out.append(f"<h3>{html.escape(model)}</h3>")
        for speed, domain in ((True, speed_domain), (False, wait_domain)):
            rows = [("writes" if key[2] == "speed" else
                     key[2] + {"on": ", thinking on", "off": ", thinking off"}.get(key[3], ""),
                     {mid: f[key] for mid, f in figures.items() if key in f}, beats[key])
                    for key in keys if (key[2] == "speed") == speed]
            if rows and domain:
                out.append(strip_chart(rows, domain, speed, machines, lab_id, threshold if speed else None))
    return "\n".join(out)


def lab_section(reports: list, machines: dict, lab_id: str, threshold: float = ACCEPTABLE_TOK_S) -> str:
    """Where the lab computer stands among the others, model by model and test by test."""
    picker = "".join(f'<option value="{html.escape(mid)}"{" selected" if mid == lab_id else ""}>'
                     f'{html.escape(machine_name(m) or mid)} ({html.escape(mid[:8])})</option>'
                     for mid, m in sorted(machines.items(), key=lambda item: machine_name(item[1])))
    form = (f'<form method="get" action="summary"><label>Lab computer: <select name="lab">'
            f'<option value="">none</option>{picker}</select></label> '
            f'<label>acceptable speed: <input name="ok" value="{threshold:g}" size="4" inputmode="decimal"> tok/s</label> '
            f'<button>Compare</button></form>')
    if lab_id not in machines:
        return form + ('<p class="note">Pick the lab computer to see how many of the others beat it. '
                       'Set LAB_MACHINE_ID to make that the default.</p>' if not lab_id else
                       f'<p class="note">No reports from computer {html.escape(lab_id)} yet.</p>')

    # Each computer's figure for each model and test, as a sort key where smaller is better.
    # Writing speed for the speed test; for the others, waiting per item, and running out of time is worse than any wait.
    figures = defaultdict(dict)
    for report in reports:
        for row in report["rows"]:
            if row["test"] == "speed":
                key = (report["model"], "", "speed", "")
                value = -row["gen_tok_s"] if reasonable_number(row.get("gen_tok_s")) else None
            else:
                key = (report["model"], str(row.get("suite") or ""), str(row["test"]), str(row.get("think")))
                wait = row.get("sec_median") if reasonable_number(row.get("sec_median")) else math.inf
                value = (1 if row.get("skipped") else 0, wait)
            if value is not None:
                figures[computer(report)][key] = value
    lab = figures.get(lab_id, {})
    others = [mid for mid in machines if mid != lab_id]
    order = {model: n for n, model in enumerate(dict.fromkeys(r["model"] for r in reports))}

    def shown(key, value):
        if key[2] == "speed":
            return f"{-value} tok/s"
        skipped, wait = value
        return ("out of time" if wait == math.inf else f"{wait} s") + (" (some out of time)" if skipped and wait != math.inf else "")

    rows, beats = [], {}
    lab = {key: lab[key] for key in sorted(lab, key=lambda k: (order.get(k[0], 99), k[1],
                                           ALL_TESTS.index(k[2]) if k[2] in ALL_TESTS else 9, k[3]))}
    for key in lab:
        model, suite, test, think = key
        better, worse, missing, share = standing(lab[key], [figures[mid].get(key) for mid in others])
        beats[key] = share
        rows.append((model, suite, test, think, shown(key, lab[key]), better, worse, missing,
                     None if share is None else f"{share}%"))
    # Overall: a computer is better than the lab's if it wins more of these rows than it loses.
    # A row it has no result for is a loss: the script leaves out models that won't fit.
    better = worse = even = 0
    for mid in others:
        wins = sum(1 for key, value in lab.items() if key in figures[mid] and figures[mid][key] < value)
        losses = sum(1 for key, value in lab.items() if key not in figures[mid] or figures[mid][key] > value)
        better, worse, even = better + (wins > losses), worse + (wins < losses), even + (wins == losses)
    speed_keys = [key for key in lab if key[2] == "speed"]
    if speed_keys:
        common = max(speed_keys, key=lambda k: sum(1 for f in figures.values() if k in f))
        ran = [-f[common] for mid, f in figures.items() if common in f and mid != lab_id]
        slow = sum(1 for v in ran if v < threshold)
        lab_ok = "fast enough" if -lab[common] >= threshold else "too slow"
        speed_line = (f"<p>On {html.escape(common[0])}, the model the most computers ran, the lab computer writes "
                      f"{-lab[common]:g} tok/s: {lab_ok} by the {threshold:g} tok/s line. {slow} of the {len(ran)} other "
                      f"computers that ran it write slower than that line.</p>")
    else:
        speed_line = ""
    headline = ""
    if others and lab:
        share = round(100 * (worse + even / 2) / len(others))
        headline = (f"<p><b>{better} better, {worse} worse</b>{f', {even} even' if even else ''}: "
                    f"the lab computer beats <b>{share}%</b> of the other computers. A computer is better if it beats "
                    f"the lab computer on more of the rows below than it loses on.</p>")
    return f"""{form}
<p>{html.escape(machine_name(machines[lab_id]))}, compared with {plural(len(others), "other computer")}.</p>
{headline}
{speed_line}
{lab_charts(lab, figures, machines, lab_id, beats, threshold)}
<p class="note"><b>faster</b> and <b>slower</b> count the other computers. For speed the figure is how fast the model
writes; for the tests it is the median wait per item, and running out of time counts as slower than any wait.
<b>didn't run</b> counts computers with no result for that row: the script leaves out a model that won't fit,
so those count as slower in <b>beats</b>, the share of the others the lab computer does better than (ties count half).</p>
{table(["model", "suite", "test", "think", "lab computer", "faster", "slower", "didn't run", "beats"], rows, 4)}"""


def summary_page(lab_id: str = "", threshold: float = ACCEPTABLE_TOK_S) -> bytes:
    reports = load_reports(latest_only=True)
    machines = {}
    for report in reports:
        machines[computer(report)] = report["machine"]
    groups = defaultdict(list)
    for row in results_table(reports):
        groups[(str(row["model"]), str(row.get("suite") or ""), str(row["test"]), str(row.get("think")))].append(row)

    # Smallest model first, by the memory it took once loaded.
    size = defaultdict(list)
    for (model, *_), rows in groups.items():
        size[model] += [r.get("memory_gb") for r in rows]
    order = {model: (median(sizes) or 0, model) for model, sizes in size.items()}
    keys = sorted(groups, key=lambda k: (order[k[0]], k[1], ALL_TESTS.index(k[2]) if k[2] in ALL_TESTS else 9, str(k[3])))

    def with_unit(value, unit):
        return None if value is None else f"{value}{unit}"

    speed, tasks = [], []
    for key in keys:
        model, suite, test, think = key
        rows = groups[key]
        if test == "speed":
            speed.append((model, suite, len(rows), with_unit(median([r.get("memory_gb") for r in rows]), " GB"),
                          with_unit(median([r.get("gpu_percent") for r in rows]), "%"),
                          median([r.get("gen_tok_s") for r in rows]), percentile([r.get("gen_tok_s") for r in rows], 0.1),
                          median([r.get("prompt_tok_s") for r in rows]), median([r.get("load_s") for r in rows])))
        else:
            scores = [100 * r["correct"] / r["total"] for r in rows
                      if reasonable_number(r.get("total")) and r["total"] > 0 and reasonable_number(r.get("correct"))]
            tasks.append((model, suite, test, think, len(rows), with_unit(median(scores), "%"),
                          median([r.get("sec_median") for r in rows]), percentile([r.get("sec_median") for r in rows], 0.9),
                          sum(1 for r in rows if r.get("skipped"))))

    ram = [m.get("ram_gb") for m in machines.values()]
    oses = defaultdict(int)
    for m in machines.values():
        oses[str(m.get("os") or "?").split(" ")[0]] += 1
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>model-bench reports</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body {{ font: 15px/1.45 system-ui, sans-serif; margin: 2rem; color: #1d1d1f; max-width: 72rem; }}
  table {{ border-collapse: collapse; margin-bottom: 2rem; }}
  th, td {{ padding: .3rem .7rem; border-bottom: 1px solid #ddd; text-align: left; white-space: nowrap; }}
  th {{ font-weight: 600; vertical-align: bottom; }}
  .n {{ text-align: right; font-variant-numeric: tabular-nums; }}
  p.note {{ color: #555; max-width: 60rem; }}
  h3 {{ margin: 1.6rem 0 .2rem; font-size: 1rem; }}
  svg.strip {{ display: block; max-width: 100%; height: auto; margin-bottom: .4rem; }}
  svg.strip .label {{ font-size: 13px; fill: #191919; }}
  svg.strip .tick {{ font-size: 11px; fill: #666; font-variant-numeric: tabular-nums; }}
  p.legend svg {{ vertical-align: -2px; }}
  form label {{ display: inline-block; margin: 0 1rem .4rem 0; }}
  form select {{ max-width: 40rem; }}
</style></head><body>
<h1>model-bench reports</h1>
<p>{plural(len(machines), "computer")}, {plural(len(reports), "model run")}.
Operating systems: {html.escape(", ".join(f"{k} {v}" for k, v in sorted(oses.items())) or "none yet")}.
Memory: median {with_unit(median(ram), " GB") or "?"}, smallest {with_unit(min((r for r in ram if r), default=None), " GB") or "?"}.</p>
<p>Download <a href="export/results.csv">results.csv</a> (one row per run and test) or
<a href="export/items.csv">items.csv</a> (one row per case, note or question).</p>
<p class="note">Each computer counts once per model: its latest run. Medians are across computers.
<b>slowest 10%</b> is the figure for the slowest tenth of computers.</p>

<h2>Lab computer</h2>
{lab_section(reports, machines, lab_id, threshold)}

<h2>Speed</h2>
{table(["model", "suite", "computers", "memory", "on GPU", "writes tok/s", "slowest 10%", "reads tok/s", "load s"], speed, 2)}

<h2>Tasks</h2>
<p class="note"><b>score</b> is the median of each computer's percent correct, over the items it answered.
<b>sec/item</b> is the median of each computer's median wait. <b>out of time</b> counts computers that skipped items:
the test ran out of its time budget, or the model was too slow to test at all. A model that does that on many laptops
is too slow for a lab.</p>
{table(["model", "suite", "test", "think", "computers", "score", "sec/item", "slowest 10%", "out of time"], tasks, 4)}
</body></html>""".encode("utf-8")


# --- HTTP ---------------------------------------------------------------------

HOME = (Path(__file__).parent / "index.html").read_bytes()  # the students' instructions


class Handler(BaseHTTPRequestHandler):
    server_version = "model-bench-collector"
    sys_version = ""

    def log_message(self, format, *args):  # no addresses in the log
        print(f"{self.log_date_time_string()} {format % args}", flush=True)

    def send(self, status: int, body: bytes, content_type="text/plain; charset=utf-8", headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, status: int, value: dict):
        self.send(status, json.dumps(value).encode(), "application/json")

    def is_admin(self) -> bool:
        header = self.headers.get("Authorization", "")
        if not ADMIN_TOKEN or not header.startswith("Basic "):
            return False
        try:
            password = base64.b64decode(header[6:]).decode().split(":", 1)[1]
        except Exception:
            return False
        return hmac.compare_digest(password.encode(), ADMIN_TOKEN.encode())

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/healthz":
            return self.send(200, b"ok")
        if path == "/":
            return self.send(200, HOME, "text/html; charset=utf-8")
        if path not in ("/summary", "/export/results.csv", "/export/items.csv"):
            return self.send(404, b"not found")
        if not self.is_admin():
            return self.send(401, b"password required", headers={"WWW-Authenticate": 'Basic realm="model-bench"'})
        if path == "/summary":
            query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
            lab = query.get("lab", [LAB_MACHINE_ID])[0]
            try:
                threshold = float(query.get("ok", [""])[0])
            except ValueError:
                threshold = ACCEPTABLE_TOK_S
            if not (math.isfinite(threshold) and 0.1 <= threshold <= 10000):
                threshold = ACCEPTABLE_TOK_S
            return self.send(200, summary_page(lab, threshold), "text/html; charset=utf-8", {"Cache-Control": "no-store"})
        reports = load_reports()
        if path == "/export/results.csv":
            body = to_csv(results_table(reports), REPORT_FIELDS + RESULT_FIELDS)
        else:
            body = to_csv(items_table(reports), REPORT_FIELDS[:3] + ["machine_id", "model"] + ITEM_FIELDS)
        name = path.rsplit("/", 1)[1]
        self.send(200, body, "text/csv; charset=utf-8",
                  {"Content-Disposition": f'attachment; filename="model-bench-{name}"', "Cache-Control": "no-store"})

    do_HEAD = do_GET

    def do_POST(self):
        if urlsplit(self.path).path != "/api/reports":
            return self.send(404, b"not found")
        if not LIMIT.allow(client_address(self)):
            return self.send_json(429, {"error": "too many reports from this address; try again in an hour"})
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.send_json(411, {"error": "Content-Length required"})
        if not 0 < length <= MAX_BODY:
            return self.send_json(413, {"error": f"a report must be under {MAX_BODY:,} bytes"})
        try:
            report = json.loads(self.rfile.read(length), parse_constant=reject_constant)  # no NaN or Infinity
        except ValueError:
            return self.send_json(400, {"error": "not valid JSON"})
        why = problem(report)
        if why:
            return self.send_json(400, {"error": why})
        stored = save(report)
        self.send_json(201 if stored else 200, {"ok": True, "duplicate": not stored})


def main() -> None:
    init_db()
    if not ADMIN_TOKEN:
        print("ADMIN_TOKEN is not set: /summary and /export are closed.", flush=True)
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"Listening on port {PORT}, storing reports in {DB_PATH}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
