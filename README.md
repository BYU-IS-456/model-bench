# model-bench

Measures what a computer can do with local [Ollama](https://ollama.com) models, on the kinds of tasks the IS 456 labs use them for. Run it on the machine you want to know about.

It is one Python file with no dependencies. It needs Python 3.9 or newer, which `uv` supplies if you don't have it, and Ollama running.

**Students:** follow the instructions at <https://model-bench.apps.chattr.io>. That page is all you need.

The rest of this README is for anyone measuring models themselves or collecting the class's results.

## How the student run works

Students run one command, `uv run https://raw.githubusercontent.com/BYU-IS-456/model-bench/main/model_bench.py --student`, after installing Ollama and uv. Their instructions are `server/index.html`, which the collector serves at `/`; change them there.

With `--student`, the script runs `CLASS_MODELS` from the smallest up. For each model it downloads the model if it isn't installed, runs the quick suite, sends the results to the collector, and deletes the model if it downloaded it. It skips models that don't fit the laptop's memory or disk, and stops before bigger models once one is too slow (see [What it measures](#what-it-measures)). Reports that can't be sent are kept in `~/.model-bench/unsent.jsonl` and sent on the next run. `~/.model-bench/id` holds a random ID for the laptop, so a laptop that runs it twice counts once.

## Choosing the models yourself

Clone the repository to run models you name yourself:

```bash
git clone https://github.com/BYU-IS-456/model-bench.git
cd model-bench
python model_bench.py qwen3:1.7b
```

Name as many models as you like, or run a whole group from `models.txt`:

```bash
python model_bench.py --tier small --pull
python model_bench.py --tier small,medium --pull --remove-after
python model_bench.py --tier small --full
```

- `--pull` downloads any model that isn't installed yet, showing its progress.
- `--remove-after` deletes each model the run downloaded once it has been measured, so a long run doesn't fill the disk. Models you already had are left alone.
- `--full` runs every case, note and question with no time budget, as the script did before the quick run became the default.
- `--submit` sends the results to the collector, as `--student` does.

On Windows, use `py` in place of `python` if `python` isn't found, or use `uv run model_bench.py`.

## What it measures

| Test | What it does | Quick (default) | `--full` |
|---|---|---|---|
| `speed` | Load time, time to first token, tokens per second when writing, and tokens per second when reading a long prompt | 150 tokens written, a 2,000-token prompt read | 300 tokens, 5,000 |
| `triage` | Applies a written policy to expense reports and answers in a fixed JSON shape. Scored against known answers. | 8 reports, covering every rule and both trick cases | 20 |
| `notes` | Classifies short free-text notes into one of two categories | 6 notes | 10 |
| `agent` | A tool-calling loop that answers questions from a small SQLite database | 2 questions, both needing more than one query | 3 |

Models that can think are run twice, with thinking off and on. On a machine without a GPU, thinking is most of the wait.

Every request uses a temperature of 0 and a context window of 8,192 tokens. A reply may run to at most 1,024 tokens with thinking off and 4,096 with it on, many times what a real answer needs; a reply that hits the limit is scored as wrong and marked in `bench_results_items.csv`.

In the quick run, three things keep a slow laptop from taking hours:

- **A time budget.** Each test stops starting new items once it has run for 90 seconds (per thinking setting; `--budget` changes it). The items it didn't reach are recorded as *skipped*, not wrong, so the score is out of the items the model answered.
- **A timeout.** One reply may take at most 180 seconds (600 with `--full`; `--timeout` changes it). A reply that takes longer is recorded as an error.
- **Too slow to bother.** If the speed test shows a model writing fewer than 5 tokens a second, its other tests are recorded as skipped. At that speed one thinking reply takes minutes, so the model is no use on that computer, and that is the result. With `--student` the bigger models are then skipped too, because they would be slower still.

## Reading the results

Each test prints one line per model, and a summary table at the end:

- **score**: how many items the model got right, out of the items it answered, and how many it skipped for time.
- **sec/item** and **worst**: the median and the longest wait for one item. For `agent`, an item is a whole question, which takes several model calls.
- **writes tok/s**: output speed.
- **reads tok/s**: how fast the model gets through its prompt. This matters most for agents, which re-read a growing conversation on every step.

Two files in the current folder are appended to on every run. Neither is committed. Each row carries the machine's name, memory, operating system and graphics, so you can combine files from several machines.

- `bench_results.csv` has one row per model and test: the numbers above, plus how much memory the loaded model took (`memory_gb`), how much of it was on a GPU (`gpu_percent`), and whether it was a `quick` or `full` run (`suite`).
- `bench_results_items.csv` has one row per case, note or question: whether the model got it right (blank if it was skipped), how long it took, what it answered and what was expected. Use it to see which items a model misses.

## Options

```
--student                the class's models, downloaded and removed as needed, results sent
--tests speed,triage     run only some tests
--think off|on|both      for models that can think (default: both)
--full                   every item, no time budget
--budget 90              seconds per test and thinking setting before it stops starting items (0: none)
--timeout 180            seconds to wait for one reply
--limit 10               run at most this many triage cases
--num-ctx 8192           context window, in tokens
--host URL               where Ollama is (default: OLLAMA_BASE_URL, or http://127.0.0.1:11434)
--submit                 send the results to the collector
--csv FILE               where to append results (default: bench_results.csv)
--models-file FILE       the list --tier reads
```

## The model lists

`--student` runs `CLASS_MODELS`, near the top of `model_bench.py`. Every student downloads every model on it that fits their laptop, so keep it short. Each entry has its download size in GB, which decides whether it fits: a model is skipped on a laptop where its size plus 1 GB is more than the laptop's memory minus 4 GB, or where there isn't room to download it. Students run the copy on `main`, so a change there reaches them the next time they run the command.

`models.txt` groups more models into `small`, `medium` and `large` by download size, for `--tier`. It was checked against [ollama.com/library](https://ollama.com/library) on 4 December 2026. New models appear often; add a line to try one.

## The report collector

`server/collector.py` receives what `--submit` and `--student` send. It is one Python file with no dependencies, and keeps each report whole, as JSON, in SQLite, so a new column in the script needs no change to the server.

| Path | What it is |
|---|---|
| `GET /` | The students' instructions, from `server/index.html` |
| `POST /api/reports` | Where the script sends one model's results. Checked for shape and size; at most 120 an hour from one address |
| `GET /summary` | Results by model, test and thinking setting, counting each laptop once per model (its latest run), and how many laptops beat the lab computer, with a chart for each model (`?lab=<machine_id>` picks another). Password |
| `GET /export/results.csv` | One row per report and test, with the laptop's hardware. Password |
| `GET /export/items.csv` | One row per report and case, note or question. Password |
| `GET /healthz` | `ok` |

The password pages use your browser's sign-in box: any user name, and `ADMIN_TOKEN` as the password. With curl: `curl -u x:"$ADMIN_TOKEN" https://model-bench.apps.chattr.io/export/results.csv -o results.csv`.

It stores no names, computer names or addresses. Addresses are kept in memory only, for the hourly limit.

### Running it

It runs as a Portainer stack on the home Docker host, behind the shared Traefik at `model-bench.apps.chattr.io` (see `homelab-infra`). Create the stack from this repository with `docker-compose.yml` and these variables:

| Variable | Value |
|---|---|
| `APPS_DOMAIN` | `apps.chattr.io` |
| `ADMIN_TOKEN` | A long random password for the pages above |
| `LAB_MACHINE_ID` | Optional: the lab computer's `machine_id`, which `/summary` compares the laptops with |
| `ACCEPTABLE_TOK_S` | Optional: the writing speed `/summary`'s charts mark as fast enough for a lab (default 10; `?ok=` tries another) |

Reports are kept in the stack's `data` volume, at `/data/reports.db`.

To run it locally instead: `ADMIN_TOKEN=secret DB_PATH=reports.db python server/collector.py`, then point the script at it with `MODEL_BENCH_URL=http://localhost:8000/api/reports`.

## Tests

```bash
cd tests && python -m unittest
```

They run the script against a fake Ollama (`tests/fake_ollama.py`) and the collector against a throwaway database, so they need neither Ollama nor a network. They check the plumbing, not any model.
