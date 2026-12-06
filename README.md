# The Shape of Inquiry

Eight language-model research labs, a hidden right answer, and forty rounds of experiments, run under different
communication networks and interventions in fixed "worlds". This repository holds the public site: every run of the
pilot (four worlds × three networks) and eight continuations of World 504 (four rescue attempts and four prize runs), replayable round by round with
the agents' posts and notebooks, plus the full event logs.

Companion to the essay "Synthetic Networked Research Institutes: The Shape of Inquiry" (Nat Hansen, Cosmos Institute
AI × Truth-Seeking grant). How AI systems were used in the project and the essay: [`AI_USE.md`](AI_USE.md).

## Layout

| Path | What it is |
|---|---|
| `docs/` | The static site (GitHub Pages serves this folder). No build step. |
| `docs/index.html`, `runs.html`, `run.html`, `about.html` | Overview, run list, replay and inspector, method and data notes |
| `docs/explore.html` | Parameter-space explorer: a rotatable 3-D surface (scientists × gap) with a trials-per-round slider; pin a setting and take it to the run builder |
| `docs/build.html`, `docs/assets/reference.js` | Run builder: world, network, incentive and roster; runs the engine's posterior-greedy Bayesian reference in the browser (paired against everyone-reads-everyone), estimates language-agent cost for any model in the engine table (Haiku, Luna and others priced from pilot token counts), downloads `run_config.json` |
| `docs/tutorial/` | Step-by-step tutorial on the network models (Zollman; Rosenstock, Bruner and O'Connor) ending with World 504 |
| `docs/data/index.json`, `docs/data/runs/*.json` | Compact per-run data read by the replay page |
| `docs/data/logs/*.events.jsonl.gz` | Full event log of each run |
| `docs/data/prompts/` | The exact model-facing text |
| `tools/check_reference.mjs` | Checks `reference.js` against the engine's published calibration tables (`node tools/check_reference.mjs`) |
| `tools/sweeps/`, `tools/sweeps_compact.py` | The Bayesian network simulations behind the explorer, and the script that packs their output into `docs/data/sweeps.json` |
| `tools/extract.py` | Rebuilds `docs/data/` from the run folders and checks the numbers against the published results |
| `engine/` | The engine that ran every community: worlds, networks, prompts, providers, spend caps, audits, and the `run_config` command that runs a configuration from the builder. See `engine/README.md` |
| `tools/check_engine_reproduces.py` | Rebuilds worlds 501–504 with `engine/` and checks all 5,248 archive and experiment records in the published logs against its draws |

## Preview locally

The pages load JSON with `fetch`, so open them through a local web server rather than as files, e.g.
`python3 -m http.server -d docs 8000` and visit http://localhost:8000.

## License

Code (`engine/`, `tools/`, the site's scripts and pages): MIT, see `LICENSE`.
Data and text (`docs/data/`, the site's prose, the tutorial): CC BY 4.0, see `LICENSE-DATA.md`.
