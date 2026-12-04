# The engine

This is the code that ran every community on the site: eight (or more) language-model research labs, a hidden
better method, and a communication network. Use it to run the pilot's design with other models, other networks,
or an intervention, and to watch the run in the site's viewer as it happens.

Everything is run from this folder (`engine/`) with `python -m`. Python 3.12.

```sh
cd engine
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./run_tests.sh                # about 5 minutes; no API keys needed or used
```

## Run a community

A run is described by a `run_config.json`. Make one on the site's builder page (`docs/build.html`), or start from
`examples/`:

- `haiku_luna_universal.json`: everyone reads everyone, no intervention
- `haiku_luna_explorer.json`: one lab is assigned the uncertain method in rounds 6–15
- `haiku_luna_bonus.json`: a 1-point bonus in rounds 6–15 for choosing the method fewer labs chose last round

Then go step by step. The first two steps are free.

```sh
# 1. Check the config and write the exact text every model will see. Read it before any paid run.
python -m netform_regimes.run_config check   examples/haiku_luna_explorer.json --world 1

# 2. A full run with scripted agents: free, no keys, about a minute. Add --watch to see it in the viewer.
python -m netform_regimes.run_config fixture examples/haiku_luna_explorer.json --worlds 1

# 3. One paid request per model, to check keys, model ids and JSON replies.
python -m netform_regimes.run_config smoke   examples/haiku_luna_explorer.json --cap 1 --project-cap 5 --confirm-paid

# 4. The real run.
python -m netform_regimes.run_config launch  examples/haiku_luna_explorer.json --world 1 --cap 2 --project-cap 5 --confirm-paid --watch
```

Paid steps need the provider's key in the environment: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, or
`OPENROUTER_API_KEY`.

**Spending.** No paid request goes out without `--confirm-paid`.
- `--cap` limits one run.
- `--project-cap` limits everything recorded in your local spend ledger (`netform/spend_ledger.jsonl`, created on
  first use).
- Each request is reserved against both caps before it is sent.

The model table and prices are in `providers.py`. Prices for non-Anthropic models come from third-party pages and
are unverified, so check them before trusting a cap. For scale, the 8-lab, 40-round runs on the site cost about
$0.57 each with Claude Haiku and GPT Luna, and about $8 with Claude Sonnet and GPT Terra.

**Watching.** `--watch` serves the site and the run folder on `http://127.0.0.1:8001`, with nothing exposed beyond
your machine. It prints a link to `run.html?live=…`. The viewer follows the run round by round, plotted over the
same-world idealized Bayesian reference. `python -m netform_regimes.run_config watch` re-serves finished runs.

**Worlds.** A world fixes the outcome of every trial a lab could run, so runs of the same world under different
networks see identical draws whenever labs make the same choice.
- Custom configs use their own seed namespace: `--world N` for N ≥ 1.
- The pilot's worlds 501–504 can be re-run with your roster and rules through an intervention-batch study file,
  which names worlds like `pilot:504` (see the docstring of `netform_regimes/intervention_batch.py`).

Outputs go to `netform_regimes/runs/custom/<config id>/` (real runs) and `netform_regimes/fixtures/` (fixture
runs). Both are ignored by git.

## Check the engine against the published runs

From the repo root:

```sh
python3 tools/check_engine_reproduces.py
```

This rebuilds worlds 501–504 and checks every archive and experiment record in the published logs
(`docs/data/logs/`, 5,248 records across the 12 pilot runs and 4 rescue branches) against the engine's draws.
Expect 0 mismatches.

## What is here

| Path | What it is |
|---|---|
| `netform/engine/` | Worlds (seeded potential outcomes), the community state machine, records and posts |
| `netform/agents/` | The model-facing prompts (`prompts.py`), the LLM adapter, scripted and Bayesian reference agents |
| `netform/runner/` | Running a community with providers, spend reservation, configs and source hashes, journals |
| `netform/contracts/`, `netform/analysis/` | Event-log schema validation and audits |
| `netform/export/`, `netform/viewer/` | Standalone replay export |
| `netform/study/soi_frozen.json` | The frozen protocol of the calibration study the pilot's prompts descend from (tests check the templates against it) |
| `netform_regimes/` | The three networks (`regimes.py`), the pilot (`pilot.py`), the rescue branches (`branch.py`, `branch_rules.py`), audits, custom runs (`run_config.py`), and intervention batches (`intervention_batch.py`) |
| `providers.py` | Model aliases, ids, prices, and one backend per provider |

`netform/runner/` also holds the commands of the earlier calibration study (`study.py`, `launch.py`,
`amendment.py`, `main_package.py`). They are kept for the record. Their run data is not part of this release, so the
tests that need it are not included. Four tests written before that study's 17 November freeze are marked
skipped, with the reason given.
