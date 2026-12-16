# Same States, Different Choices

[![WACV 2027 · Vision4Neuro](https://img.shields.io/badge/WACV%202027-Vision4Neuro-1f4e79)](paper/wacv2027/vision4neuro_camera.pdf)
[![project page](https://img.shields.io/badge/project%20page-agents%20live%20in%20the%20browser-0e7a63)](https://muhammadhakami.github.io/human_rat_choices/)
[![tests](https://github.com/MuhammadHakami/human_rat_choices/actions/workflows/tests.yml/badge.svg)](https://github.com/MuhammadHakami/human_rat_choices/actions/workflows/tests.yml)
[![Lean 4](https://img.shields.io/badge/Lean%204-11%20theorems%2C%20no%20sorry-7b3fe4)](proofs_ml/ProofsML)
[![licence](https://img.shields.io/badge/code-Apache--2.0-lightgrey)](LICENSE)

**Human decisions improve same-goal maze transfer, and shape forgetting and vision–language–action geometry.**
[paper](paper/wacv2027/vision4neuro_camera.pdf) · [supplement](paper/wacv2027/vision4neuro_camera_supp.pdf) · [project page](https://muhammadhakami.github.io/human_rat_choices/) · Lean proofs: [core](proofs/Proofs), [Mathlib](proofs_ml/ProofsML)

People (in VR) and rats (in a real arena) solved the **same** mazes ([de Cothi et al. 2022](https://doi.org/10.5281/zenodo.6734981)).
Identical visual agents are trained on their recorded choices, or on random **legal** moves at the **same states**.
What remains is the effect of the *choice*, not of the coverage.

| Recorded people vs rats, same maze and start | Agents trained on each choice set, same start, a room none of them has seen |
|:---:|:---:|
| ![animals](assets/animals_config16_start9.gif) | ![agents](assets/agents_seed1000_room0A_familiar_trial9.gif) |
| `python play.py animals` | `python play.py agents` |

![story](paper/wacv2027/figs/fig_camera_story.png)

## Results

30 paired seeds · 16 fresh rooms registered before any outcome · 95% CIs · percentage points (pp).
`python tools/check_readme_numbers.py` checks every number below against the records **and** the paper.

| | | |
|---|---|---|
| **Transfer** | frozen agents in never-seen rooms: human choices − legal moves at the same states | **+9.9 pp** [6.9, 12.9] · −8.2 pp revisits · moved goal +2.0 pp |
| **Rats** | rat choices − legal moves | +0.9 pp [−2.7, 4.4] |
| **Forgetting** | old goal kept after learning the new one, with / without a latent-cause gate | **43%** / 4.7% |
| **Brain circuit** | mushroom-body circuit (three-factor rule + awake replay) vs PPO on the new goal, same retention | **+12.4 pp** [3.8, 21.1] · TOST p = .02 |
| **Vision–language–action** | one view predicts the move but not the route · unpaired alignment of networks trained on the same choices | **75%** vs 47% · FOSCTTM 0.06 |
| **Never-seen rooms** (supplement) | hippocampal goal map: new goal there / old goal kept · PPO, new goal there | **83%** / 100% · 28% |
| **Why agents repeat** (supplement, stage 8) | a dopamine dip at *every* visited place: old goal in a never-seen room · new goal | 73 → **100%** (+27.3 [21.4, 33.3]) · 83 → 89% |
| **Four properties, one spiking circuit** (supplement) | goal map, single-spike Kenyon cells, wall penalty 0.10: new / old goal in the trained room · in a never-seen room | 98.9% / 99.0% · **90.6%** / 98.9% |
| **Animals' own layouts** (supplement) | humans · rats · frozen agents · goal map, old / new goal | 97% · 85% · 55–57% · 66% / 70% |
| **Recorded brains** (supplement) | human hippocampus ↔ human-trained hidden layer vs ↔ the view, beyond space | ρ 0.12 vs 0.01 |

<p>
<img src="paper/wacv2027/figs/fig_camera_kpi.png" width="100%"><br>
<img src="paper/wacv2027/figs/fig_view_route.png" width="49%"> <img src="paper/wacv2027/figs/fig_camera_showcase.png" width="49%">
</p>

## Project page

[![project page](assets/site_preview.png)](https://muhammadhakami.github.io/human_rat_choices/)

The paper's weights, renderer, place-belief filter and circuit, ported to JavaScript (`site/js/sim.js`) and checked against Python step by step.

| Play: any agents, any room; move the goal, edit walls | Rosetta geometry: distance = 1 − CKA | Recorded brains on the same states |
|:---:|:---:|:---:|
| ![play](assets/page_play_cards.png) | ![rosetta](assets/page_rosetta_map.png) | ![brains](assets/page_brain_panels.png) |
| pill = room · goal | hidden ↔ action 0.58, image ↔ action 0.09 | human towns: every network right of view ■ and caption ▲ |

<img src="assets/page_your_turn_phone.png" width="230" align="right" alt="Your turn on a phone: camera, memory map, pad">

**Your turn**: the task with the agents' information (camera, bump, last move, place belief; 45 moves) in the paper's four tests; the goal is shown only where the agents learned it. Keys or a thumb pad; the reveal scores you against the paper's agents.

**Memory over time** (development study, not a registered test): our goal memory and the Continuous Memory Machine's memory rebuilt with local rules, side by side in the same spiking circuit, deciding live in looped random episodes; each shows its recalled goal field, planning map, slots or dips, short-term delay line and the drive behind every move. Weights from `tools/build_site_memory.py`; no CMM code is used.

**What each agent is thinking** (development analysis, pre-registered): the goal-map circuit, the human-trained and rat-trained networks and classical PPO in one live episode; each agent's inner state is mapped into the text space of the [Platonic JEPA](https://github.com/galilai-group/platonic-reasoning) by one ridge map fitted on 100 moments, and read as descriptions of where it is, what is ahead, where the goal is and its next move, drawn against the truth. In never-seen rooms every network's next move reads out above the best constant guess; no agent's goal direction does. Maps from `tools/build_site_platonic.py` The same section tests what each agent *uses*, in the four-level design of Yang & Liu (2026): recognition (wall ahead), behavior (open moves), decision (next move) and prediction (best move to the goal). Each level's subspace of the hidden layer is erased and compared with 20 matched random subspaces; the goal is steered to a new cell; history is removed. In the circuit, erasing any level of the hidden layer does nothing beyond random, while silencing its memory stops it reaching the goal and moving its memory sends it to the new goal; no network can be steered that way. Three of the four registered predictions failed, and the page says so. Readers can erase a level or move the circuit's memory live. GPU twin of the page simulator: `tools/twin.py` (`python tools/twin.py parity DIR` checks it against bun traces from `tools/twin_export.mjs`); study: `tools/levels_study.py`; page data: `tools/build_site_levels.py`.

**Checked against real brains** (pre-registered 2026-12-16, one development rat excluded): public recordings from 7 rats on a W-track ([DANDI 000978](https://dandiarchive.org/dandiset/000978)) and 11 patients in virtual towns ([Zenodo 8058006](https://zenodo.org/records/8058006)), both CC BY 4.0; the agents retrace the same steps. The circuit's place map is more like the recorded hippocampus than its Kenyon-cell habits: ρ 0.55 vs 0.16 in rat CA1 (+0.39 [0.17, 0.60]), 0.28 vs 0.17 in patients (+0.11 [0.05, 0.18]). The *Thinking* reader, unchanged, puts rat CA1 cells into words on unseen trips: arm 61%, direction 52%, reward near 73% (chance 25, 25, 50). Not held, one of two primaries: the rat's next turn (55%) was not separable from the circuit's (52%). In rats an untrained network ties with the map (0.47), and the map is hand-built, so a match is a check, not a discovery.

![Seven rats' CA1 cells and our place map recover the track; habit cells do not](assets/page_brain_draw.png)

**A scanned fly in ARC-AGI-3** (pre-registered 2026-12-10): [NeuroMechFly](https://doi.org/10.1038/s41592-024-02497-y), a body built from a scan of a real fly, walks real [ARC-AGI-3](https://arcprize.org/arc-agi/3) levels compiled to 3-D MuJoCo physics. Its odour memory is the mushroom body as wired in [FlyWire](https://flywire.ai); five spiking wall neurons behind its 2 × 721-ommatidia compound eyes stand in for a map. Six recorded episodes play with the eyes, the wall neurons and the odour drive in step. On 23 layouts its eyes never trained on, it solves 55 of 69 runs seeing the walls, 56 of 69 given the map and 56 of 69 with no wall sense: seeing cuts how often it heads for a wall (0.7 against 2.4 per 100 decisions) but does not raise the solve rate, because food odour does not enter walls. When the odour reaches it less than half as often, the seeing fly still solves 55 of 69 runs while the fly given the map drops to 46 and the fly with no wall sense to 45; why it beats the map was not tested. A Claude Sonnet agent harness solved 0 of the 3 levels it was given. Limits: position and heading are read from the simulator, the wall neurons are our own model and not wiring from the brain scan, goals are set by a fixed rule and not by the game's win condition. Where it fails: on the seven far-goal layouts of the 13 trained controllers, with the goal six plume lengths away and an aversive odour in between, the fly solves 3 of 21 runs seeing and 3 of 21 given the map, below the best controller steering by the same odour (2 of 7 layouts); that pre-registered prediction failed. Data from `tools/build_site_fly.py` (records in the embodiome repository).

**Poster and talk**: [`poster/poster.pdf`](poster/poster.pdf) (48 × 24 in) and [`talk/talk.pptx`](talk/talk.pptx), built by `poster/build.py` and `talk/build.py`.

Also live: *Inside the model*, *Learn & forget*, *Humans vs rats*, *Same state, different choices*, every chart with every seed, *Asked in review*.

<br clear="right">

## Reproduce

```mermaid
flowchart LR
  Z[("Zenodo 6734981<br/>rats + humans, 25 mazes")] -->|"setup.sh · import_tartarus.py"| S["recorded choices<br/>at visited states"]
  S -->|"BC on choices / legal moves / shuffled,<br/>then PPO · prior_seeds30"| P["6 priors × 30 seeds"]
  P -->|"fresh_rooms_confirm<br/>v4n_camera_ready"| T1["16 fresh rooms<br/>familiar + moved goal"]
  P -->|"moved_goal_learning · kpi<br/>context_gating · brainlike 1–8"| L["learners: PPO · local rules<br/>circuit stages 1–8"]
  L --> T2["4 probes: new / old goal<br/>× trained / never-seen room"]
  P --> T3["shared_mazes · brain_* · rosetta_*<br/>animals' layouts · recorded brains · geometry"]
  L --> T3
  T1 & T2 & T3 -->|"analyse"| N["analysis.json → camera_numbers.tex<br/>figures · site/data"]
```

Every study writes `data/audit/<study>/PROTOCOL.json` (script hash, design, predictions) **before** any outcome, then per-seed records, then `analysis.json`. Finished records are never recomputed: a script skips outputs that exist.

### 0 · Install and play (CPU)

```bash
bash setup.sh && source .venv/bin/activate   # venv + raw maze data from Zenodo (81 MB, md5-checked); not redistributed here
python play.py animals                        # people vs rats            -> outputs/animals_*.gif
python play.py agents                         # four agents, same start  -> outputs/agents_*.gif   (~15 s)
```

| Try | |
|---|---|
| another maze or start (25 × 10) | `play.py animals --config 6 --start 4` |
| moved goal · second room of a pair · window · agents · seed | `play.py agents --goal moved` · `--room 3 --unseen` · `--show` · `--models human_bc rat_bc rat_sham cold_ppo` · `--seed 1017` (after `setup.sh --models`) |

### 1 · Numbers, figures, proofs from the shipped records (CPU, minutes)

```bash
python scripts/v4n_camera_numbers_claude.py                       # -> paper/wacv2027/camera_numbers.tex (no number is typed by hand)
for f in story kpi showcase learning diag; do python scripts/figs/fig_camera_${f}_claude.py; done; python scripts/figs/fig_view_route_claude.py
bash scripts/build_v4n_camera.sh                                  # -> both PDFs (pdflatex + bibtex)
(cd proofs && lake build) && (cd proofs_ml && lake exe cache get && lake build)   # Lean 4: 11 theorems, no sorry
python tools/build_site_data.py && bash tools/build_site.sh && bun tools/serve.ts _site 8000   # the project page
```

### 2 · Train (GPU)

`W N` = worker index / number of workers · `bash setup.sh --models --records` fetches all 180 checkpoints and the large records · times on one RTX 3090.

| Trains | `scripts/…` · commands | |
|---|---|---|
| **priors**: 6 arms × 30 seeds; behaviour cloning on recorded choices, legal moves or shuffled choices, then PPO | `prior_seeds30_claude.py prereg · queue W N` | 3 h |
| **frozen transfer**, 16 fresh rooms | `fresh_rooms_confirm_claude.py check · generate · run main W N · analyse` | 1 h |
| moved goal, greedy readout, loops, belief | `v4n_camera_ready_claude_20261031.py prereg · probe COND W N · bcacc · analyse` | |
| **learning the moved goal**: PPO, local rules | `v4n_moved_goal_learning_claude_20261031.py prereg · calib W N · pick · test W N · analyse` | 3 h |
| forgetting, generalisation, spiking | `v4n_kpi_claude_20261031.py check · kpi W N · snn W N` | |
| latent-cause gate G0 / G1 / G2 | `v4n_context_gating_claude_20261103.py check · prereg · run W N · analyse` | 3 h |
| **brain circuit, stages 1–8** (Optuna on dev rooms, one test per winner) | `v4n_brainlike{,2,…,8}_claude_*.py check · prereg · search W TRIALS · best · test W N · analyse` | test 20–40 min |
| the animals' own layouts 6–25 | `v4n_shared_mazes_claude_20261107.py check · prereg · run W N · analyse` | 1.5 h |
| recorded brains on the same states (sources in each PROTOCOL.json) | `v4n_brain_{mazes,arenas}_claude_*.py check · prereg · collect · analyse` · `v4n_brain_rosetta_claude_20261108.py prereg · analyse` | CPU |
| which part resembles which brain; the reader on rat cells (GPU; `platonic-jepa-wiki-bert-l` in `../external_repos/hf/`) | `v4n_brain_geometry_claude_20261216.py check · prereg · run`, then `v4n_brain_geometry_analyse_claude_20261216.py` | 10 min |
| Rosetta geometry and retrieval (`setup.sh --rosetta`) | `v4n_rosetta_matched_claude_20261031.py check · prereg · moments · features · analyse · closed W N` · `v4n_rosetta_brains_claude_20261103.py prereg · collect · features · jobs W · summary` | |

Stage-2/3 commands assert the registered device (`CUDA_VISIBLE_DEVICES=1`). On the same GPU model a re-run reproduces the records exactly.

### 3 · Validate and test

| Check | Command | Expect |
|---|---|---|
| each study's self-test | `python scripts/<study>.py check` | `check ok` |
| a re-run equals the shipped records | `mv data/audit/v4n_brainlike_20261103/test /tmp/shipped && CUDA_VISIBLE_DEVICES=0 python scripts/v4n_brainlike_claude_20261103.py test 0 1 && python tools/compare_records.py /tmp/shipped data/audit/v4n_brainlike_20261103/test` | `identical 90  different 0` |
| README ↔ records ↔ paper | `python tools/check_readme_numbers.py` | `37/37` |
| theorems | `lake build` in `proofs/`, `proofs_ml/` | no `sorry` |
| browser = Python: one episode, 64 learning steps | `bun site/test/parity.mjs` | `parity ok` (≤ 3e-6) |
| 100 reference episodes, step by step | `python tools/golden_many.py && bun site/test/parity_many.mjs` | `parity_many ok` |
| learned agents vs their records | `bun site/test/learned.mjs` | CIs through 0; stages 7–8 `0.0 pp` |
| wall-penalty agents and the spiking goal map vs their records | `bun site/test/learned.mjs wall` | CIs through 0; spiking goal map `0.0 pp` |
| memory section (ours and local-rule CMM) vs their records | `bun site/test/memory.mjs` | `memory ok`; trained rooms `0.0 pp` |
| thinking section: browser readout vs the Python record | `bun site/test/platonic.mjs` | `20000/20000`, `platonic ok` |
| fly section: recordings whole, bars = their dots = runs solved | `bun site/test/fly.mjs` | `fly data ok` |
| medicine section: live damage demo vs the registered records | `bun site/test/lesion.mjs` | `damage demo ok` |
| medicine section in a browser, desktop and phone | `bun site/test/lesion_browser.mjs http://localhost:8000/` | `medicine section live ok` |
| biology section and medicine pictures vs the records | `bun site/test/bio.mjs` | `bio ok` |
| real-brain section vs the registered analysis, with the failed prediction | `bun site/test/brain.mjs` | `brain ok` |
| map-damage study: rerun and score | `bun tools/lesion_study.mjs test`, then `python tools/lesion_analysis.py` | P1–P4 `True` |
| frozen agents vs their records | `bun site/test/frozen.mjs REF.json` (`{arm: {seed: successes/30}}`) | CI through 0 |
| never-seen rooms leak nothing | `bun site/test/leakage.mjs` | cue rows identical (`0.00e+0`) |
| path length, move budget | `bun site/test/efficiency.mjs` | `… 14 (budget 45)` |
| why agents loop (stage-8 diagnosis) | `bun site/test/loops.mjs` | trapped %, bumps per kind |
| the page in a browser | `bun site/test/browser.mjs http://localhost:8000/` | `errors: []` |
| fly section in a browser: video, eyes, wall neurons in step | `bun site/test/fly_browser.mjs http://localhost:8000/` | `fly section live ok` |
| the page on a phone (390 px), *Your turn* by taps | `bun site/test/mobile.mjs http://localhost:8000/` | `overflowing elements: []`, `"success":true` |

`tests.yml` runs the CPU checks on every push; `pages.yml` builds `site/` into the `gh-pages` branch that GitHub Pages serves.

## Repository

| | |
|---|---|
| `play.py` · `scripts/` · `arc_fly/` | viewer · every experiment, analysis, figure (byte-identical to the registered code) · maze utilities |
| `data/audit/v4n_*` · `data/wacv/seeds30/` | protocols, records, analyses · the six seed-1000 checkpoints |
| `paper/` · `docs/` · `proofs*/` · `site/` · `tools/` | LaTeX + PDFs · protocols, review response · Lean 4 · project page · exporters and checks |

## Data and licences

- **Code:** Apache-2.0.
- **Raw behaviour:** de Cothi et al., *Current Biology* 2022 ([Zenodo 10.5281/zenodo.6734981](https://doi.org/10.5281/zenodo.6734981), "other-open"); downloaded by `setup.sh`, **not redistributed**.
- **Upstream, on request:** [unpaired-rosetta](https://github.com/dominik-schnaus/unpaired-rosetta) (`fdfad84`, MIT); [MICrONS foundation model](https://doi.org/10.1038/s41586-025-08829-y) predictions (supplement only).

```bibtex
@inproceedings{hakami2027samestates,
  title     = {Same States, Different Choices: Human Decisions Improve Same-Goal Maze Transfer and Shape Forgetting and Vision--Language--Action Geometry},
  author    = {Hakami, Muhammad Y.},
  booktitle = {WACV Workshops (Vision4Neuro)}, year = {2027}}
```
