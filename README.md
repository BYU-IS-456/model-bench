# model-bench

Measures what a computer can do with local [Ollama](https://ollama.com) models, on the kinds of tasks the IS 456 labs use them for. Run it on the machine you want to know about.

It is one Python file with no dependencies. You need Python 3.9 or newer and Ollama running.

## Run it

```bash
git clone https://github.com/BYU-IS-456/model-bench.git
cd model-bench
python model_bench.py qwen3:1.7b
```

Name as many models as you like, or run a whole group from `models.txt`:

```bash
python model_bench.py --tier small --pull
python model_bench.py --tier small,medium --pull --remove-after
```

- `--pull` downloads any model that isn't installed yet.
- `--remove-after` deletes each model the run downloaded once it has been measured, so a long run doesn't fill the disk. Models you already had are left alone.

On Windows, use `py` in place of `python` if `python` isn't found.

## What it measures

| Test | What it does |
|---|---|
| `speed` | Load time, time to first token, tokens per second when writing, and tokens per second when reading a prompt of about 5,000 tokens |
| `triage` | Applies a written policy to 20 expense reports and answers in a fixed JSON shape. Scored against known answers. |
| `notes` | Classifies 10 short free-text notes into one of two categories |
| `agent` | A tool-calling loop that answers three questions from a small SQLite database |

Models that can think are run twice, with thinking off and on. On a machine without a GPU, thinking is most of the wait.

Every request uses a temperature of 0 and a context window of 8,192 tokens.

## Reading the results

Each test prints one line per model, and a summary table at the end:

- **score**: how many items the model got right.
- **sec/item** and **worst**: the median and the longest wait for one item. For `agent`, an item is a whole question, which takes several model calls.
- **writes tok/s**: output speed. Around 10 tokens per second is where waiting starts to feel slow.
- **reads tok/s**: how fast the model gets through its prompt. This matters most for agents, which re-read a growing conversation on every step.

The run also reports how much of the model was on a GPU. Results are appended to `bench_results.csv` (not committed), with the machine's name and processor on each row, so you can combine files from several machines.

## Options

```
--tests speed,triage     run only some tests
--think off|on|both      for models that can think (default: both)
--limit 10               run fewer triage cases
--num-ctx 8192           context window, in tokens
--host URL               where Ollama is (default: OLLAMA_BASE_URL, or http://localhost:11434)
--timeout 600            seconds to wait for one reply
--csv FILE               where to append results
--models-file FILE       the list --tier reads
```

## The model list

`models.txt` groups models into `small`, `medium` and `large` by download size. It was checked against [ollama.com/library](https://ollama.com/library) on 4 December 2026. New models appear often; add a line to try one.
