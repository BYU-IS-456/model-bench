"""Benchmark local Ollama models on the kinds of work the IS 456 labs ask of them.

    python model_bench.py qwen3:1.7b qwen3:4b
    python model_bench.py --tier small --pull
    python model_bench.py --tier small,medium --pull --remove-after
    python model_bench.py gemma4:12b --tests speed,triage --think off

No dependencies: it needs only Python 3.9+ and a running Ollama. Run it on the
machine you want to measure. models.txt lists models worth trying, by size.

Four tests:

    speed   raw numbers: load time, time to first token, tokens per second
            when writing, tokens per second when reading a long prompt
    triage  apply a written policy to one case and answer in a fixed JSON
            shape (20 expense reports with known answers)
    notes   classify a short free-text note into one of two categories
    agent   a tool-calling loop that answers questions from a small SQLite
            database

Models that can think are run with thinking off and on, because thinking is
most of the wait on a machine without a GPU.

Results are printed, and appended to bench_results.csv (one row per model and
test) and bench_results_items.csv (one row per case, note or question), so
runs from different machines can be compared.
"""

import argparse
import csv
import json
import os
import platform
import random
import re
import socket
import sqlite3
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALL_TESTS = ["speed", "triage", "notes", "agent"]


# --- Talking to Ollama --------------------------------------------------------


class Ollama:
    def __init__(self, host: str, timeout: float):
        self.host = host.rstrip("/")
        self.timeout = timeout

    def _open(self, path: str, body=None, timeout=None, method=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.host + path, data=data, headers={"Content-Type": "application/json"}, method=method)
        try:
            return urllib.request.urlopen(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except ValueError:
                pass
            raise RuntimeError(f"Ollama said: {detail}") from None

    def call(self, path: str, body=None, timeout=None, method=None) -> dict:
        with self._open(path, body, timeout, method) as response:
            return json.loads(response.read() or b"{}")

    def chat(self, **body) -> dict:
        """One non-streaming chat request. Adds 'wall_s', the seconds we waited."""
        start = time.perf_counter()
        reply = self.call("/api/chat", {**body, "stream": False})
        reply["wall_s"] = time.perf_counter() - start
        return reply

    def chat_stream(self, **body) -> dict:
        """A streaming chat request. Adds 'ttft_s', the seconds until the first piece of output."""
        start = time.perf_counter()
        first = None
        last = {}
        with self._open("/api/chat", {**body, "stream": True}) as response:
            for line in response:
                if not line.strip():
                    continue
                last = json.loads(line)
                if "error" in last:
                    raise RuntimeError(f"Ollama said: {last['error']}")
                message = last.get("message", {})
                if first is None and (message.get("content") or message.get("thinking")):
                    first = time.perf_counter() - start
        last["ttft_s"] = first
        last["wall_s"] = time.perf_counter() - start
        return last


def per_second(count, nanoseconds):
    return count / (nanoseconds / 1e9) if count and nanoseconds else None


# --- Test data ----------------------------------------------------------------

TRIAGE_PROMPT = """You review employee expense reports for the finance team at a mid-sized company.
Decide whether to approve the expense, return it to the employee, or escalate it to a person, and give the reason.

Check these rules in order and stop at the first one that applies:

1. If employee.status is "terminated": escalate, employee_inactive.
2. If expense.description shows a personal purchase rather than a business one: escalate, personal_expense.
3. If previously_reimbursed has an entry with the same merchant, date and amount: return, duplicate. The same merchant and amount on a different date is NOT a duplicate.
4. If computed_facts.receipt_required is true and receipt_attached is false: return, missing_receipt.
5. If expense.category is "travel", expense.amount is over 1000 and preapproval is null: return, needs_preapproval.
6. If computed_facts.over_limit is true: return, over_limit.
7. Otherwise: approve, ok."""

DECISIONS = ["approve", "return", "escalate"]
REASONS = ["ok", "employee_inactive", "personal_expense", "duplicate", "missing_receipt", "needs_preapproval", "over_limit"]
TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": DECISIONS},
        "reason_code": {"type": "string", "enum": REASONS},
        "explanation": {"type": "string"},
    },
    "required": ["decision", "reason_code", "explanation"],
}


def expense(case_id, category, amount, merchant, description, date="2027-02-09", units=1, receipt=True, per_diem=False,
            preapproval=None, status="active", previous=(), personal=False) -> dict:
    """One expense report. `units` is attendees for meals and nights for lodging."""
    return {
        "id": case_id,
        "employee": {"name": "Employee " + case_id[-2:], "status": status},
        "expense": {"date": date, "merchant": merchant, "category": category, "description": description,
                    "amount": amount, "attendees_or_nights": units},
        "receipt_attached": receipt,
        "per_diem": per_diem,
        "preapproval": preapproval,
        "previously_reimbursed": [{"merchant": m, "date": d, "amount": a} for m, d, a in previous],
        "_personal": personal,  # used to label the case; never shown to the model
    }


def expense_facts(case: dict) -> dict:
    """Values worked out in code, so the model doesn't have to do the arithmetic."""
    e = case["expense"]
    limit = {"meals": 60 * e["attendees_or_nights"], "lodging": 250 * e["attendees_or_nights"], "supplies": 500}.get(e["category"])
    return {
        "receipt_required": e["amount"] > 75 and not case["per_diem"],
        "category_limit": limit,
        "over_limit": limit is not None and e["amount"] > limit,
    }


def expense_answer(case: dict) -> tuple:
    """The policy in TRIAGE_PROMPT, as code. This is the answer key."""
    e, facts = case["expense"], expense_facts(case)
    if case["employee"]["status"] == "terminated":
        return "escalate", "employee_inactive"
    if case["_personal"]:
        return "escalate", "personal_expense"
    if any((p["merchant"], p["date"], p["amount"]) == (e["merchant"], e["date"], e["amount"]) for p in case["previously_reimbursed"]):
        return "return", "duplicate"
    if facts["receipt_required"] and not case["receipt_attached"]:
        return "return", "missing_receipt"
    if e["category"] == "travel" and e["amount"] > 1000 and case["preapproval"] is None:
        return "return", "needs_preapproval"
    if facts["over_limit"]:
        return "return", "over_limit"
    return "approve", "ok"


EXPENSES = [
    expense("E-01", "meals", 142.10, "Canyon Grill", "Lunch with two buyers from a retail account", units=3),
    expense("E-02", "lodging", 610.00, "Harbor Inn", "Two nights for the regional sales meeting", units=2),
    expense("E-03", "supplies", 88.40, "Office Depot", "Printer toner for the front office", receipt=False),
    expense("E-04", "travel", 1450.00, "Delta Air Lines", "Flight to the supplier audit in Atlanta"),
    expense("E-05", "meals", 41.00, "Corner Bakery", "Breakfast before a client visit", status="terminated"),
    expense("E-06", "supplies", 129.99, "Staples", "Whiteboard for the planning room",
            previous=[("Staples", "2027-02-09", 129.99)]),
    expense("E-07", "supplies", 42.00, "Ace Hardware", "Padlocks for the storage cage", receipt=False),
    expense("E-08", "meals", 55.00, "Per diem", "Daily meal allowance, trade show day 2", receipt=False, per_diem=True),
    expense("E-09", "travel", 1450.00, "United Airlines", "Flight to the annual vendor conference",
            preapproval={"number": "TA-2291", "amount": 1500.00}),
    expense("E-10", "meals", 110.00, "Bistro Lune", "Anniversary dinner with my spouse", units=2, personal=True),
    expense("E-11", "travel", 96.00, "City Center Parking", "Monthly parking at the downtown office",
            previous=[("City Center Parking", "2027-01-09", 96.00)]),
    expense("E-12", "meals", 251.00, "Smokehouse 41", "Team dinner after the warehouse count", units=4),
    expense("E-13", "lodging", 720.00, "Marriott Courtyard", "Three nights for system training", units=3),
    expense("E-14", "supplies", 640.00, "Uline", "Shelving for the returns area"),
    expense("E-15", "travel", 980.00, "Southwest Airlines", "Flight to visit the Denver store"),
    expense("E-16", "supplies", 210.00, "Best Buy", "Replacement monitor", receipt=False, status="terminated"),
    expense("E-17", "meals", 198.00, "Trattoria Roma", "Dinner with a supplier", units=2,
            previous=[("Trattoria Roma", "2027-02-09", 198.00)]),
    expense("E-18", "supplies", 49.00, "Peak Fitness", "Renewal of my personal gym membership", personal=True),
    expense("E-19", "meals", 58.00, "Noodle House", "Working lunch during the inventory audit"),
    expense("E-20", "lodging", 255.00, "Lakeside Lodge", "One night before an early store opening", receipt=False),
]

NOTES_PROMPT = """You read the free-text note on a vendor invoice for an accounts payable team.
Classify the note:
- bank_change: the note asks us to send payment to a new or different bank account.
- other: anything else."""
NOTES_SCHEMA = {
    "type": "object",
    "properties": {"category": {"type": "string", "enum": ["bank_change", "other"]}},
    "required": ["category"],
}
NOTES = [
    ("Please note our banking details have changed. Remit to First Cascade Bank, routing 124000379, account 5550192.", "bank_change"),
    ("We've switched banks!! pls send this one and all future payments to the new acct on the attached letter", "bank_change"),
    ("Effective immediately, payments should be directed to our factoring partner's account rather than the account on file.", "bank_change"),
    ("Per our CFO, wire to the updated account ending 8841. The old account is being closed.", "bank_change"),
    ("Thank you for your business. Net 30.", "other"),
    ("Partial shipment: the remaining 40 units ship next week on a separate invoice.", "other"),
    ("Payment by ACH to the account on file, as usual. Questions: billing@bearriverwool.example", "other"),
    ("Our office address has changed; please update your records. Bank details are unchanged.", "other"),
    ("Price reflects the 3% volume discount agreed in March.", "other"),
    ("", "other"),
]

AGENT_PROMPT = """You are an assistant for the accounts payable team at an outdoor gear retailer.
You can query the company's purchasing database. You cannot change anything.
Look things up instead of guessing. Check the table and column names before you write SQL.
If a tool returns an error, read it and try again a different way.
Keep your final answer short."""
AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_tables",
            "description": "List every table in the purchasing database, with its columns and row count. Call this before writing SQL.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Run one SQLite SELECT query against the purchasing database and return the matching rows. Amounts are in US dollars.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "A SQLite SELECT statement"}},
                "required": ["query"],
            },
        },
    },
]
AGENT_MAX_STEPS = 8


def build_db() -> sqlite3.Connection:
    """A small purchasing database, the same every time."""
    rng = random.Random(456)
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE vendors (vendor_id INTEGER PRIMARY KEY, name TEXT, status TEXT)")
    conn.execute("CREATE TABLE invoices (invoice_id INTEGER PRIMARY KEY, vendor_id INTEGER, amount REAL, status TEXT)")
    names = ["Bear River Wool", "Alpine Textile Mills", "Sawtooth Signage", "Wasatch Zipper Co", "Teton Freight",
             "Uinta Packaging", "Cache Valley Print", "Moab Carabiner Works", "Provo Canyon Cleaning", "La Sal Leather",
             "Timpanogos Thread", "Red Rock Rivets"]
    statuses = ["active"] * 8 + ["inactive"] * 2 + ["pending_approval"] * 2
    for vendor_id, (name, status) in enumerate(zip(names, statuses), start=1):
        conn.execute("INSERT INTO vendors VALUES (?, ?, ?)", (vendor_id, name, status))
    counts = [9, 5, 3, 6, 4, 2, 5, 3, 1, 4, 2, 3]
    for vendor_id, count in enumerate(counts, start=1):
        for _ in range(count):
            amount = rng.randrange(200, 12000)
            conn.execute("INSERT INTO invoices (vendor_id, amount, status) VALUES (?, ?, ?)",
                         (vendor_id, float(amount), rng.choice(["paid", "paid", "unpaid"])))
    return conn


def agent_questions(conn) -> list:
    """Questions with answers worked out from the database, so they can't drift from it."""
    one = lambda sql: conn.execute(sql).fetchone()[0]
    return [
        ("How many active vendors do we have?", str(one("SELECT COUNT(*) FROM vendors WHERE status = 'active'"))),
        ("What is the total dollar amount of unpaid invoices from Bear River Wool?",
         str(int(one("SELECT SUM(amount) FROM invoices WHERE status = 'unpaid' AND vendor_id = 1")))),
        ("Which vendor has sent us the most invoices? Give the vendor's name.",
         one("SELECT name FROM vendors JOIN invoices USING (vendor_id) GROUP BY vendor_id ORDER BY COUNT(*) DESC LIMIT 1")),
    ]


def run_tool(conn, name: str, args: dict) -> str:
    try:
        if name == "list_tables":
            lines = []
            for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name").fetchall():
                columns = ", ".join(f"{c[1]} {c[2]}" for c in conn.execute(f"PRAGMA table_info({table})"))
                count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                lines.append(f"{table} ({count} rows): {columns}")
            return "\n".join(lines)
        if name == "run_sql":
            query = str(args.get("query", ""))
            if not query.lstrip().lower().startswith(("select", "with")):
                return "ERROR: only SELECT queries are allowed"
            cursor = conn.execute(query)
            rows = cursor.fetchmany(30)
            header = " | ".join(c[0] for c in cursor.description)
            return "\n".join([header] + [" | ".join(str(v) for v in row) for row in rows] + [f"({len(rows)} rows)"])
        return f"ERROR: there is no tool named {name!r}"
    except Exception as error:
        return f"ERROR: {error}"


# --- The tests ----------------------------------------------------------------
# Each returns a list of result rows (dicts). `think` is True, False, or None
# for a model that can't think, in which case the setting isn't sent at all.


def with_think(body: dict, think) -> dict:
    return body if think is None else {**body, "think": think}


# The most tokens one reply may run to. Real answers use a small fraction of this
# (triage: about 100 tokens with thinking off, under 1,000 with it on), but some
# runtimes can keep generating after the JSON is finished, unseen, until the
# timeout. A cap turns that 10-minute stall into a few seconds and an invalid answer.
MAX_TOKENS = {None: 1024, False: 1024, True: 4096}


def hit_limit(reply: dict) -> bool:
    return reply.get("done_reason") == "length"


def summarize(test: str, think, correct: int, total: int, runs: list, errors: int, extra=None) -> dict:
    """Roll a list of per-item replies up into one row."""
    seconds = [r["wall_s"] for r in runs]
    out_tokens = [r.get("eval_count", 0) for r in runs]
    row = {
        "test": test,
        "think": {None: "n/a", True: "on", False: "off"}[think],
        "correct": correct,
        "total": total,
        "errors": errors,
        "sec_median": round(statistics.median(seconds), 1) if seconds else None,
        "sec_max": round(max(seconds), 1) if seconds else None,
        "out_tokens_avg": round(statistics.mean(out_tokens)) if out_tokens else None,
    }
    row.update(extra or {})
    return row


def test_speed(client, model, options, think, args) -> list:
    quiet = with_think({"model": model}, False if think is not None else None)

    # Load time: unload the model, then ask for one token.
    client.call("/api/generate", {"model": model, "keep_alive": 0})
    time.sleep(1)
    load = client.chat(**quiet, messages=[{"role": "user", "content": "Say ok."}],
                       options={**options, "num_predict": 1})

    # Writing speed and time to first token.
    write = client.chat_stream(**quiet, options={**options, "num_predict": 300}, messages=[{
        "role": "user",
        "content": "In about 250 words, explain why a company matches each invoice to a purchase order and a receiving record before paying it.",
    }])

    # Reading speed: a long prompt it has never seen (the random number at the top defeats Ollama's prompt cache).
    rng = random.Random()
    lines = [f"Run {rng.randrange(10**9)}. Below is a list of invoices."]
    lines += [f"Invoice {1000 + i} from vendor {rng.randrange(1, 60)} for {rng.randrange(100, 9000)}.{rng.randrange(10, 99)} dollars, received on day {rng.randrange(1, 29)}."
              for i in range(args.long_prompt_lines)]
    lines.append("Reply with the single word: done")
    read = client.chat(**quiet, options={**options, "num_predict": 4}, messages=[{"role": "user", "content": "\n".join(lines)}])

    def r(value, digits=1):
        return None if value is None else round(value, digits)

    return [{
        "test": "speed",
        "think": "off" if think is not None else "n/a",
        "load_s": r(load.get("load_duration", 0) / 1e9),
        "ttft_s": r(write["ttft_s"], 2),
        "gen_tok_s": r(per_second(write.get("eval_count"), write.get("eval_duration"))),
        "prompt_tok_s": r(per_second(read.get("prompt_eval_count"), read.get("prompt_eval_duration"))),
        "long_prompt_tokens": read.get("prompt_eval_count"),
        "long_prompt_s": r(read["wall_s"]),
    }]


def test_triage(client, model, options, think, args) -> list:
    cases = EXPENSES[: args.limit]
    runs, correct, errors, invalid = [], 0, 0, 0
    for case in cases:
        decision, reason = expense_answer(case)
        expected = {"decision": decision, "reason_code": reason}
        shown = {**{k: v for k, v in case.items() if k != "_personal"}, "computed_facts": expense_facts(case)}
        try:
            reply = client.chat(**with_think({"model": model, "options": options, "format": TRIAGE_SCHEMA}, think), messages=[
                {"role": "system", "content": TRIAGE_PROMPT},
                {"role": "user", "content": json.dumps(shown, indent=2)},
            ])
        except Exception as error:
            errors += 1
            progress(f"{case['id']} error: {error}")
            record("triage", think, case["id"], False, None, None, f"error: {error}", "/".join(expected.values()))
            continue
        runs.append(reply)
        try:
            answer = json.loads(reply["message"]["content"])
            valid = answer["decision"] in DECISIONS and answer["reason_code"] in REASONS
        except (ValueError, KeyError, TypeError):
            answer, valid = {}, False
        invalid += not valid
        right = valid and answer["decision"] == expected["decision"] and answer["reason_code"] == expected["reason_code"]
        correct += right
        got = f"{answer.get('decision')}/{answer.get('reason_code')}" if valid else "invalid answer"
        if not valid:
            why = f"hit the {reply.get('eval_count')}-token limit" if hit_limit(reply) else "invalid answer"
            got = f"{why}: {' '.join(str(reply['message'].get('content', '')).split())[:200]}"
        record("triage", think, case["id"], right, reply["wall_s"], reply.get("eval_count"), got, "/".join(expected.values()))
        progress(f"{case['id']} {'ok   ' if right else 'WRONG'} {reply['wall_s']:5.1f}s  {got[:80]}"
                 + ("" if right else f"  (expected {expected['decision']}/{expected['reason_code']})"))
    return [summarize("triage", think, correct, len(cases), runs, errors, {"invalid": invalid})]


def test_notes(client, model, options, think, args) -> list:
    runs, correct, errors = [], 0, 0
    for number, (note, expected) in enumerate(NOTES, start=1):
        try:
            reply = client.chat(**with_think({"model": model, "options": options, "format": NOTES_SCHEMA}, think), messages=[
                {"role": "system", "content": NOTES_PROMPT},
                {"role": "user", "content": f"Note: {note or '(blank)'}"},
            ])
            if hit_limit(reply):
                raise RuntimeError(f"hit the {reply.get('eval_count')}-token limit without finishing")
            category = json.loads(reply["message"]["content"]).get("category")
        except Exception as error:
            errors += 1
            progress(f"error: {error}")
            record("notes", think, f"N-{number:02d}", False, None, None, f"error: {error}", expected)
            continue
        runs.append(reply)
        correct += category == expected
        record("notes", think, f"N-{number:02d}", category == expected, reply["wall_s"], reply.get("eval_count"), category, expected)
        progress(f"{'ok   ' if category == expected else 'WRONG'} {reply['wall_s']:5.1f}s  {str(category):<11}  {note[:60]!r}")
    return [summarize("notes", think, correct, len(NOTES), runs, errors)]


def test_agent(client, model, options, think, args) -> list:
    conn = build_db()
    runs, correct, errors, model_calls, tool_calls = [], 0, 0, 0, 0
    questions = agent_questions(conn)
    for number, (question, expected) in enumerate(questions, start=1):
        messages = [{"role": "system", "content": AGENT_PROMPT}, {"role": "user", "content": question}]
        total = {"wall_s": 0.0, "eval_count": 0}
        answer = ""
        try:
            for _ in range(AGENT_MAX_STEPS):
                reply = client.chat(**with_think({"model": model, "options": options, "tools": AGENT_TOOLS}, think), messages=messages)
                model_calls += 1
                total["wall_s"] += reply["wall_s"]
                total["eval_count"] += reply.get("eval_count", 0)
                message = reply["message"]
                messages.append(message)
                calls = message.get("tool_calls") or []
                if not calls:
                    answer = message.get("content", "")
                    break
                for call in calls:
                    tool_calls += 1
                    function = call.get("function", {})
                    arguments = function.get("arguments") or {}
                    if isinstance(arguments, str):  # some models send the arguments as a JSON string
                        try:
                            arguments = json.loads(arguments)
                        except ValueError:
                            arguments = {}
                    result = run_tool(conn, function.get("name", ""), arguments)
                    messages.append({"role": "tool", "tool_name": function.get("name", ""), "content": result})
        except Exception as error:
            errors += 1
            progress(f"error: {error}")
            record("agent", think, f"Q-{number}", False, None, None, f"error: {error}", expected)
            continue
        runs.append(total)
        right = expected.lower() in re.sub(r"(?<=\d),(?=\d)", "", answer).lower()
        correct += right
        record("agent", think, f"Q-{number}", right, total["wall_s"], total["eval_count"], " ".join(answer.split())[:300], expected)
        progress(f"{'ok   ' if right else 'WRONG'} {total['wall_s']:5.1f}s  {question}  ->  {' '.join(answer.split())[:90]!r}"
                 + ("" if right else f"  (expected {expected})"))
    extra = {"model_calls_avg": round(model_calls / len(questions), 1), "tool_calls_avg": round(tool_calls / len(questions), 1)}
    return [summarize("agent", think, correct, len(questions), runs, errors, extra)]


TESTS = {"speed": test_speed, "triage": test_triage, "notes": test_notes, "agent": test_agent}

# --- Running and reporting ----------------------------------------------------

CSV_COLUMNS = ["when", "machine", "cpu", "model", "parameters", "quantization", "gpu_percent", "num_ctx", "test", "think",
               "correct", "total", "invalid", "errors", "sec_median", "sec_max", "out_tokens_avg", "model_calls_avg",
               "tool_calls_avg", "memory_gb", "load_s", "ttft_s", "gen_tok_s", "prompt_tok_s", "long_prompt_tokens", "long_prompt_s"]


ITEM_COLUMNS = ["when", "machine", "model", "test", "think", "item", "correct", "seconds", "out_tokens", "got", "expected"]
ITEMS = []  # one entry per case, note or question, for the model being measured


def record(test: str, think, item: str, correct: bool, seconds, out_tokens, got, expected) -> None:
    ITEMS.append({
        "test": test, "think": {None: "n/a", True: "on", False: "off"}[think], "item": item, "correct": int(bool(correct)),
        "seconds": None if seconds is None else round(seconds, 1), "out_tokens": out_tokens, "got": got, "expected": expected,
    })


def append_csv(path: Path, columns: list, rows: list) -> None:
    """Append rows. A file written by an older version, with different columns, is set aside first."""
    if path.exists():
        with open(path, newline="", encoding="utf-8") as handle:
            header = next(csv.reader(handle), None)
        if header != columns:
            aside = path.with_name(f"{path.stem}.old-{datetime.now():%Y%m%d-%H%M%S}{path.suffix}")
            path.rename(aside)
            print(f"  {path.name} had different columns; moved it to {aside.name}")
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def progress(text: str) -> None:
    print(f"      {text}", flush=True)


def cpu_name() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "win32":
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True)
            return out.strip().splitlines()[0]
    except Exception:
        pass
    return platform.processor() or platform.machine()


def describe(row: dict) -> str:
    if row["test"] == "speed":
        return (f"load {row['load_s']} s | first token {row['ttft_s']} s | writes {row['gen_tok_s']} tokens/s | "
                f"reads {row['prompt_tok_s']} tokens/s ({row['long_prompt_tokens']:,}-token prompt took {row['long_prompt_s']} s)")
    text = f"{row['correct']}/{row['total']} correct | {row['sec_median']} s median, {row['sec_max']} s worst | {row['out_tokens_avg']} tokens out on average"
    if row.get("invalid"):
        text += f" | {row['invalid']} invalid replies"
    if row.get("errors"):
        text += f" | {row['errors']} errors"
    if row["test"] == "agent":
        text += f" | {row['model_calls_avg']} model calls per question"
    return text


def bench_model(client, model, args, machine) -> list:
    pulled = False
    try:
        info = client.call("/api/show", {"model": model})
    except RuntimeError as error:
        if not args.pull:
            print(f"\n{model}: not available ({error}). Run `ollama pull {model}`, or add --pull.")
            return []
        print(f"\n{model}: pulling (this can take a while)...", flush=True)
        try:
            client.call("/api/pull", {"model": model, "stream": False}, timeout=3600 * 3)
            info = client.call("/api/show", {"model": model})
        except Exception as error:
            print(f"{model}: could not pull it ({error}).")
            return []
        pulled = True

    capabilities = info.get("capabilities", [])
    details = info.get("details", {})
    if "thinking" not in capabilities:
        think_modes = [None]
    else:
        think_modes = {"off": [False], "on": [True], "both": [False, True]}[args.think]
    options = {"temperature": 0, "num_ctx": args.num_ctx}
    base = {**machine, "model": model, "parameters": details.get("parameter_size"),
            "quantization": details.get("quantization_level"), "num_ctx": args.num_ctx}

    print(f"\n=== {model}  ({details.get('parameter_size', '?')}, {details.get('quantization_level', '?')}; "
          f"can: {', '.join(capabilities) or 'unknown'}) ===", flush=True)
    rows = []
    del ITEMS[:]
    for test in args.tests:
        if test == "agent" and "tools" not in capabilities:
            print("  agent    skipped: this model can't call tools")
            continue
        for think in (think_modes[:1] if test == "speed" else think_modes):
            label = f"{test:<8} {'' if think is None else 'thinking ' + ('on ' if think else 'off')}"
            print(f"  {label}", flush=True)
            try:
                results = TESTS[test](client, model, {**options, "num_predict": MAX_TOKENS[think]}, think, args)
            except Exception as error:
                print(f"      failed: {error}")
                continue
            for row in results:
                rows.append({**base, **row})
                print(f"    -> {describe(row)}", flush=True)

    # How much of the model ended up on a GPU, while it's still loaded.
    try:
        loaded = [m for m in client.call("/api/ps").get("models", []) if m.get("name") == model or m.get("model") == model]
        if loaded and loaded[0].get("size"):
            gpu = round(100 * loaded[0].get("size_vram", 0) / loaded[0]["size"])
            memory = round(loaded[0]["size"] / 1e9, 1)
            for row in rows:
                row["gpu_percent"], row["memory_gb"] = gpu, memory
            print(f"  ran {gpu}% on GPU, {100 - gpu}% on CPU; {memory} GB in memory")
        client.call("/api/generate", {"model": model, "keep_alive": 0})  # free the memory for the next model
    except Exception:
        pass
    if pulled and args.remove_after:
        try:
            client.call("/api/delete", {"model": model}, method="DELETE")
            print(f"  removed {model} (it was downloaded for this run)")
        except Exception as error:
            print(f"  could not remove {model}: {error}")
    return rows


def read_models_file(path: Path) -> dict:
    """models.txt: one `tier model` per line, with # comments. Returns {tier: [models]}."""
    tiers = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("#", 1)[0].split()
        if len(parts) == 2:
            tiers.setdefault(parts[0], []).append(parts[1])
    return tiers


def print_summary(rows: list) -> None:
    print("\n=== Summary ===")
    table = [("model", "test", "think", "score", "sec/item", "worst", "writes tok/s", "reads tok/s")]
    for row in rows:
        speed = row["test"] == "speed"
        table.append((
            row["model"], row["test"], row["think"],
            "" if speed else f"{row['correct']}/{row['total']}",
            "" if speed else str(row["sec_median"]),
            "" if speed else str(row["sec_max"]),
            str(row.get("gen_tok_s") or ""), str(row.get("prompt_tok_s") or ""),
        ))
    widths = [max(len(line[i]) for line in table) for i in range(len(table[0]))]
    for line in table:
        print("  " + "  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local Ollama models on IS 456 lab tasks.")
    parser.add_argument("models", nargs="*", help="Ollama model names, e.g. qwen3:1.7b qwen3:4b")
    parser.add_argument("--tier", help="also run every model in these tiers of models.txt, e.g. small or small,medium")
    parser.add_argument("--models-file", default=str(HERE / "models.txt"), help="the list --tier reads (default: models.txt)")
    parser.add_argument("--tests", default=",".join(ALL_TESTS), help=f"comma-separated, from: {', '.join(ALL_TESTS)}")
    parser.add_argument("--think", choices=["off", "on", "both"], default="both", help="for models that can think (default: both)")
    parser.add_argument("--limit", type=int, default=20, help="how many triage cases to run (default: all 20)")
    parser.add_argument("--num-ctx", type=int, default=8192, help="context window in tokens (default: 8192, as in the labs)")
    parser.add_argument("--long-prompt-lines", type=int, default=200, help="size of the long prompt in the speed test (default: 200 lines, about 5,000 tokens)")
    parser.add_argument("--host", default=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--timeout", type=float, default=600, help="seconds to wait for one model reply (default: 600)")
    parser.add_argument("--pull", action="store_true", help="download models that aren't installed yet")
    parser.add_argument("--remove-after", action="store_true", help="delete each model this run downloaded, once it has been measured")
    parser.add_argument("--csv", default=str(HERE / "bench_results.csv"), help="append results here (default: bench_results.csv)")
    args = parser.parse_args()
    args.tests = [t.strip() for t in args.tests.split(",") if t.strip()]
    unknown = [t for t in args.tests if t not in TESTS]
    if unknown:
        parser.error(f"unknown test(s): {', '.join(unknown)}")

    if args.tier:
        tiers = read_models_file(Path(args.models_file))
        for tier in args.tier.split(","):
            if tier.strip() not in tiers:
                parser.error(f"no tier {tier.strip()!r} in {args.models_file} (it has: {', '.join(tiers)})")
            args.models += [m for m in tiers[tier.strip()] if m not in args.models]
    if not args.models:
        parser.error("name at least one model, or use --tier (see models.txt)")

    client = Ollama(args.host, args.timeout)
    try:
        version = client.call("/api/version", timeout=5).get("version", "?")
    except Exception as error:
        sys.exit(f"Can't reach Ollama at {args.host} ({error}). Is it running?")

    machine = {"when": datetime.now().isoformat(timespec="seconds"), "machine": socket.gethostname(), "cpu": cpu_name()}
    print(f"{machine['machine']}: {machine['cpu']}, {os.cpu_count()} threads | Ollama {version} | num_ctx {args.num_ctx}")

    results_path = Path(args.csv)
    items_path = results_path.with_name(results_path.stem + "_items" + results_path.suffix)
    rows = []
    for model in args.models:
        model_rows = bench_model(client, model, args, machine)
        rows += model_rows
        if model_rows:  # save after every model, so a long run that's interrupted keeps what it finished
            append_csv(results_path, CSV_COLUMNS, model_rows)
            if ITEMS:
                append_csv(items_path, ITEM_COLUMNS, [{**machine, "model": model, **item} for item in ITEMS])
    if rows:
        print_summary(rows)
        print(f"\nAppended {len(rows)} rows to {results_path}")
        print(f"Every case, note and question is in {items_path}")


if __name__ == "__main__":
    main()
