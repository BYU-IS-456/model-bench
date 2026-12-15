# model-bench

Measures what a computer can do with local [Ollama](https://ollama.com) models, on the kinds of tasks the IS 456 labs use them for. Run it on the machine you want to know about.

It is one Python file with no dependencies. It needs Python 3.9 or newer, which `uv` supplies if you don't have it, and Ollama running.

- **Students:** follow [Run it on your laptop](#run-it-on-your-laptop). It's three steps and one command.
- **Anyone measuring specific models:** see [Choosing the models yourself](#choosing-the-models-yourself).
- **Collecting the class's results:** see [The report collector](#the-report-collector).

## Run it on your laptop

This tests a few small language models on your laptop and sends the course how well they ran. The results decide which models the labs use, so they need to come from laptops like yours, fast or slow.

You'll type commands into a **terminal**:

- **macOS:** press ⌘ Space, type `Terminal`, press Return.
- **Windows:** open the Start menu, type `PowerShell`, and open **Windows PowerShell**.
- **Linux:** you know where it is.

To run a command, paste it into the terminal and press Enter (Return on a Mac).

### Step 1: Install Ollama

Ollama runs language models on your own computer. You'll use it all semester, so keep it afterwards.

- **macOS or Windows:** download it from <https://ollama.com/download>, install it, and **open the Ollama app**. You'll see a small llama icon in the menu bar (Mac) or system tray (Windows) while it runs. If a chat window opens, you can close it; the icon stays.
- **Linux:** run

    ```bash
    curl -fsSL https://ollama.com/install.sh | sh
    ```

    It asks for your password and sets Ollama up to start on its own.

Check that it's running: open <http://localhost:11434> in your web browser. It should say **Ollama is running**.

If you already installed Ollama with `mise` (in Lab 0), it doesn't start by itself. Run `ollama serve` in its own terminal window and leave that window open until you're done.

### Step 2: Install uv

`uv` runs Python programs, and fetches Python too if your computer doesn't have it. If you already have it (`uv --version` prints a version), skip this step.

- **macOS or Linux:**

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

- **Windows (PowerShell):**

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

Then **close the terminal and open a new one**, so it can find `uv`. Check with `uv --version`.

### Step 3: Run the test

Before you start:

- **Plug your laptop in**, and don't let it go to sleep. Many laptops slow down on battery, and that would make the results look worse than your laptop really is.
- **Use a good internet connection.** It downloads several models, one at a time, up to about 11 GB in all. Home internet is better than campus Wi-Fi.
- **Have at least 8 GB of free disk space.** Each model is deleted again once it has been measured.
- **Close other programs** that use a lot of memory or processor, like games or video calls. The test measures speed, and other programs slow it down.

Then run this one command (the same on macOS, Windows and Linux):

```bash
uv run https://raw.githubusercontent.com/BYU-IS-456/model-bench/main/model_bench.py --student
```

It starts with the smallest model and works up. For each model it:

1. downloads the model, if you don't already have it,
2. measures its speed, then asks it to do three kinds of lab tasks, with and without "thinking",
3. sends the results to the course,
4. deletes the model if it downloaded it. Models you already had, like `qwen3:1.7b` from Lab 0, stay.

**It's normal to see `WRONG` on many lines.** It's testing the model, not you or your laptop. Small models get a lot wrong.

How long it takes depends on your laptop and your internet. Each test stops starting new questions after 90 seconds. If a model is too slow on your laptop to be any use, it skips the rest of that model's tests and the bigger models. Either way, it finishes by itself and prints **Done. Thank you!** at the end.

You can stop it at any time with **Ctrl+C**. The models it finished are already sent, and it deletes the model it was working on if it downloaded it.

### What it sends

After each model it sends:

- your laptop's **processor, memory, graphics card, operating system and Ollama version**
- each model's **scores and timings**, and each answer it gave to the test questions
- a **random ID** for your laptop, kept in a `.model-bench` folder in your home folder, so that running it twice counts as one laptop, not two

It does **not** send your name, your computer's name, your files, or anything else about you.

It also writes the same results to two files in the folder you ran it from: `bench_results.csv` and `bench_results_items.csv`. You can delete them.

### If something goes wrong

**`Can't reach Ollama`**: Ollama isn't running. Open the Ollama app (macOS, Windows), or run `ollama serve` in another terminal window. Check <http://localhost:11434> again, then rerun the command.

**`uv: command not found`, or `uv is not recognized`**: open a new terminal window after installing uv. If that doesn't help, run the install command from Step 2 again and read what it prints at the end.

**`could not send the results`**: the results are saved on your laptop and sent the next time you run the command. Run it again once you're back online. It measures every model again, which is fine: your laptop still counts once.

**`skipping ...: it needs about N GB of memory`**: that model is too big for your laptop. That's fine, and it's expected on laptops with 8 GB of memory.

**Your laptop got hot, or the fans got loud**: that's normal while a model runs.

**It stopped partway and a model is still on your disk**: run `ollama list` to see your models and `ollama rm <name>` to delete one. Keep `qwen3:1.7b`; the labs use it.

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
| `POST /api/reports` | Where the script sends one model's results. Checked for shape and size; at most 120 an hour from one address |
| `GET /summary` | Results by model, test and thinking setting, counting each laptop once per model (its latest run). Password |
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

Reports are kept in the stack's `data` volume, at `/data/reports.db`.

To run it locally instead: `ADMIN_TOKEN=secret DB_PATH=reports.db python server/collector.py`, then point the script at it with `MODEL_BENCH_URL=http://localhost:8000/api/reports`.

## Tests

```bash
cd tests && python -m unittest
```

They run the script against a fake Ollama (`tests/fake_ollama.py`) and the collector against a throwaway database, so they need neither Ollama nor a network. They check the plumbing, not any model.
