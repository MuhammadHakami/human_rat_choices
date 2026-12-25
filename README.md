# Same States, Different Choices

[![WACV 2027 · Vision4Neuro](https://img.shields.io/badge/WACV%202027-Vision4Neuro-1f4e79)](paper/wacv2027/vision4neuro_camera.pdf)
[![project page](https://img.shields.io/badge/project%20page-agents%20live%20in%20the%20browser-0e7a63)](https://muhammadhakami.github.io/human_rat_choices/)
[![tests](https://github.com/MuhammadHakami/human_rat_choices/actions/workflows/tests.yml/badge.svg)](https://github.com/MuhammadHakami/human_rat_choices/actions/workflows/tests.yml)
[![Lean 4](https://img.shields.io/badge/Lean%204-18%20theorems%2C%20no%20sorry-7b3fe4)](proofs_ml/ProofsML)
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

**What each layer knows, and one missing wire** (reader: descriptive, 5 agents; wire: pre-registered): a linear reader on each layer of the goal-map circuit, fitted in 8 rooms and read in the other 8. Where the agent is reads best from the place filter (98%, chance 18%). Whether the way ahead is blocked reads from the eye at 100% and from the goal map, which picks the move, at 52% (chance 50%). Which way the moved goal lies reads best from the goal map (74%, chance 32%). So the eye was wired to the map with a local rule learned from the agent's own bumps in its home room. On 14 other agents in rooms they never learned in, wall bumps fell from 2.53 to 1.94 per trial (−0.59 [−0.72, −0.46]; every agent improved; told the true walls: 1.65; wired to the wrong views: 6.50) and arrivals did not change (+0.1 points [−0.4, 0.7]). Records in `data/audit/v4n_eye_to_map_20261217/`, from `tools/eye_to_map.mjs`; run on CPU.

**Checked against real brains** (pre-registered 2026-12-16, one development rat excluded): public recordings from 7 rats on a W-track ([DANDI 000978](https://dandiarchive.org/dandiset/000978)) and 11 patients in virtual towns ([Zenodo 8058006](https://zenodo.org/records/8058006)), both CC BY 4.0; the agents retrace the same steps. The circuit's place map is more like the recorded hippocampus than its Kenyon-cell habits: ρ 0.55 vs 0.16 in rat CA1 (+0.39 [0.17, 0.60]), 0.28 vs 0.17 in patients (+0.11 [0.05, 0.18]). The *Thinking* reader, unchanged, puts rat CA1 cells into words on unseen trips: arm 61%, direction 52%, reward near 73% (chance 25, 25, 50). Not held, one of two primaries: the rat's next turn (55%) was not separable from the circuit's (52%). In rats an untrained network ties with the map (0.47), and the map is hand-built, so a match is a check, not a discovery.

![Seven rats' CA1 cells and our place map recover the track; habit cells do not](assets/page_brain_draw.png)

**A scanned fly smells and tastes its way through a real ARC-AGI-3 puzzle** (pre-registered 2026-12-25). LS20 is an [ARC-AGI-3](https://arcprize.org/arc-agi/3) game: step on the tile that turns the key until it fits, then enter the locked goal. We built its first level in 3-D physics, square for square, and the official engine plays along: every square the body enters is sent to it as a move, and a wall stands in the goal's doorway exactly while the engine says that the key does not fit. A drop of sugar lies on the key tile and another in the goal. The body is [NeuroMechFly](https://doi.org/10.1038/s41592-024-02497-y); the brain is the whole [FlyWire](https://flywire.ai) scan, 138,639 neurons, run live with the published spiking model of [Shiu et al. 2024](https://doi.org/10.1038/s41586-024-07763-9), nothing refitted. Smell drives its receptor neurons and is scored by the scanned mushroom body, which picks the way. When the mouth is over sugar, its sugar receptor neurons fire; if the brain then fires MN9, the motor neuron that pushes out the proboscis, the fly stands still and eats, and that drop and its smell are gone. With both senses it solves 10 of 10 runs, in 13 to 37 moves (fewest possible 13, 42 allowed). Without taste it solves 0 of 10: it turns the key but never eats, so the first smell never lets it go. Without smell 0 of 10, without eyes 9 of 10. In the brain alone sugar drives MN9 at 71 spikes a second, smell at 0, sugar with bitter at 0.4, and sugar in a brain with its receivers shuffled at 0. Eyes: 7.2 headings into a wall every 10 seconds against 39.9 without them (−32.7 [−64.5, −9.3]). Ours, not from the scan: the sugar and its smell, the five wall neurons behind its eyes, a 0.9 s smell memory, the rule that it stands still while MN9 fires, the length of a meal, and its position, read from the simulator. This is level 1; the other levels follow. Code and records: `arc_fly/ls20.py`, `arc_fly/whole_brain.py` and `data/audit/fly_arc_ls20_20261225/` in the embodiome repository.

**Sixteen real levels, one fly** (pre-registered 2026-12-25). The same fly, with one set of settings chosen on made-up boards, played all seven levels of LS20 and all nine of TU93, five runs each, judged live by the official engines. Springs carry the body as the game carries its player, a lost life puts it back on the start, and sugar lies on every tile that still has to change the key, on the game's own refills and in the goal. It solves five levels. LS20 level 1: 5 of 5 (fewest moves 13, best possible 13). Level 4, with eight springs, a paint tile and a shape tile: 5 of 5 (61, best possible 43). Level 5, with a tile that moves and 21 moves to a life: 3 of 5 (58, best possible 44). TU93 level 1: 5 of 5, each in the fewest moves there are (18). TU93 level 7, past two guards: 4 of 5, each in the fewest moves (14), by the version that pays no attention to guards. LS20 levels 2, 3, 6 and 7 and the other guarded levels of TU93 were never solved: the fly goes to the nearest smell and does not plan. Two of five predictions failed: we expected at least six levels by the first version (it solved 4), and we expected keeping away from guards to help (it solved 0 of 40 guarded runs, against 4 without). The replays saved for the guarded levels are those of the second version. The page shows all sixteen; pictures and films from `poster/levels.py`, data from `tools/build_arc_wall.py`.

**TU93 level 1, step by step** (pre-registered 2026-12-24). TU93 is an [ARC-AGI-3](https://arcprize.org/arc-agi/3) game whose whole task is to walk a maze from its start to its exit. We built level 1 in 3-D physics and put [NeuroMechFly](https://doi.org/10.1038/s41592-024-02497-y) in it, a body scanned from a real fly, whose smells are scored by the mushroom body as wired in [FlyWire](https://flywire.ai). *Solved* means that the body stands on the exit and that the game's own engine accepts the walk within its 50 moves. As scanned, the fly solves 0 of 3 runs: its brain avoids a second smell placed in the maze. With that fear switched off and nothing else changed it solves 3 of 3, in 18, 20 and 32 moves; [`proofs/Proofs/Tu93.lean`](proofs/Proofs/Tu93.lean) proves that the first walk is valid and that none is shorter. With a short smell memory as well it solves 2 of 3, without eyes 1 of 3, with its learned smell values erased 0 of 3; a PPO network in its place, given the wall map, solves 2 of 3. Over all nine mazes of the game, with the moving guards of levels 2 to 9 left out, the fly with memory and fear off comes within one cell of the exit in 26 of 27 runs, without eyes 25 of 27, with fear on 21 of 27, PPO 22 of 27. We had predicted that fear would cost exits over all nine mazes; it does so clearly on level 1, where the second smell lies on the way out, but not over the nine (difference per run -0.19 [-0.52, 0.07]). Its eyes change how often it heads for a wall every 10 seconds: 12.5 against 28.5 times (difference -16.0 [-18.6, -13.7], nine mazes). Ours, not from the scan: the smell at the exit, the five wall neurons, the memory and switching off the fear; position and heading come from the simulator. Levels 2 to 9 are not solved, because their guards move. An earlier count stopped one cell short of the exit and added the last move; the numbers here come from the stricter test registered after we saw that.

**The same fly on 30 more level layouts, walking to a goal we chose** (pre-registered 2026-12-10; steering repaired and the test registered again 2026-12-18): [NeuroMechFly](https://doi.org/10.1038/s41592-024-02497-y), a body built from a scan of a real fly, walks real ARC-AGI-3 levels compiled to 3-D MuJoCo physics. Its odour memory is the mushroom body as wired in [FlyWire](https://flywire.ai); five spiking wall neurons behind its 2 × 721-ommatidia compound eyes stand in for a map. Six recorded episodes play with the eyes, the wall neurons and the odour drive in step. **Correction:** the fly first shown here walked in loops. Our code sent the walking controller a forward and a turn command where it takes a left-leg and a right-leg command, so a fly aimed straight at its target curved right. We repaired the steering, added a 0.9 s memory of the odour it just smelled (four leaky units of ours, not wiring from the scan) and ran the registered test again on the same levels, seeds and budget. On 23 layouts its eyes never trained on, all three flies now solve 69 of 69 runs (before the repair: 55 seeing the walls, 56 given the map, 56 with no wall sense), also when the odour reaches them less than half as often (before: 55, 46, 45). With the steering repaired and nothing added, the seeing fly solves 67 of 69 runs (63 at the thin plume) and walks 4.7 times the shortest path; the smell memory accounts for the rest. With both, the seeing fly walks 2.4 times the shortest path, down from 11.0. Seeing cuts how often it heads for a wall (2.1 against 7.1 times every 10 seconds) but does not change whether it arrives, because food odour does not enter walls. The earlier thin-plume result, eyes 9 runs above the map, did not survive the repair and is withdrawn. A Claude Sonnet agent harness solved 0 of the 3 levels it was given. Limits: position and heading are read from the simulator, the wall neurons and the smell memory are our own model and not wiring from the brain scan, goals are set by a fixed rule and not by the game's win condition. Far goals: on the seven far-goal layouts of the 13 trained controllers, with the goal six plume lengths away and an aversive odour in between, that fly solved 0 of 21 runs, seeing or given the map. The cause was its decision rule: it added the two odours, so the nearer aversive odour masked the food and the fly fled into a corner. With one rule of ours, pre-registered before its test runs (while the fly smells food, its fear of the other odour is off), the seeing fly solves 21 of 21 runs at 1.6 times the shortest path and 21 of 21 given the map, above the best controller steering by the same odour (2 of 7 layouts). The 23 near layouts stay at 69 of 69 for all three flies. **Ablation** (pre-registered 2026-12-19, 507 runs, 255 of 255 repeated runs equal the earlier ones): the scanned fly with nothing added solves 67 of 69 near runs and 0 of 21 far runs; with the smell memory only, 69 and 0; with the rule only, 67 and 21; with both, 69 and 21. The memory fixes near goals and halves the walk (from 6.0 to 3.0 times the shortest path), the rule opens the far goals, and neither does the other's job. In this smell model some food is always smelled, so the rule is the same as no fear at all: a fly without fear makes the same run on 21 of 21 far and 77 of 78 near runs. It does not show that a fly smells food from 60 cm, and it is not evidence for a context-dependent switch, though a fly's mushroom body has one for vinegar and CO2 (Bräcker et al. 2013, Current Biology 23:1228; Lewis et al. 2015, Current Biology 25:2203). With what its mushroom body learned erased, the fly solves 0 of 23 near and 1 of 7 far runs (one seed); with fear off, though, only the sign of the brain's food score steers it, not its size. A PPO network put in the fly's place, with the same inputs and outputs, the same body and the wall map, solves 21 of 21 far runs and 43 of 69 near runs. The rule, the memory and the search are ours, not wiring from the scan. When the food is too weak to smell from the start and the fly has to search (a count of visits per place and a preference for keeping its heading), it solves 19 of 21 runs if fear returns whenever the smell is lost, and 21 of 21 with no fear at all (pre-registered follow-up, 42 runs); both misses are on one layout. Data from `tools/build_site_fly.py` (records in the embodiome repository).

**Three gaps we went after** (each pre-registered 2026-12-24; protocols, pilots and results in `data/audit/`). *Goals far from any memory* (four or more cells away, 14 agents, unseen rooms): the shipped circuit finds 17% of them within three tries of 45 moves and 31% within eight. With one more rule, memory first and then the nearest place it has not seen, and with the eyes warning the map of gaps, it finds 83% and 99.6%; PPO finds 23% and 42%. An old goal is still found on the first try 98.6% of the time (100% before). `proofs_ml/ProofsML/Explore.lean` proves that this search stands on any goal it can reach within (places) × (unseen places) moves, given that the agent knows where it is. *Ageing* (one room, eight goals one after the other): without knowing when to give up on old places, late goals take 1.9 times the moves of early ones; when the agent also learns how often an old place still pays, they take 0.84 times [0.80, 0.89], and recall stays the same. *Real photographs* ([TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), freiburg2_pioneer_slam, CC BY 4.0, not redistributed): the circuit's 144-number eye with a local rule, taught by the depth camera on the first 60% of a robot's drive and read on the rest (1,190 views). Asked which of two views is blocked, a plain linear unit is right 60% of the time [47, 74], the Kenyon-cell layer 83% [71, 93], and the same layer taught with shifted outcomes 65% [49, 78]. As a yes-or-no answer for one view it is right 64% of the time (balanced) [50.5, 78], 6 points above the linear unit with an interval that includes zero. One hall and one robot; it reads one fact from a picture and does not drive. A first registration of this test was withdrawn before its test data were read, because its pilot had one blocked picture in 90.

**Poster and talk**: [`poster/poster_flat.pdf`](poster/poster_flat.pdf) (48 × 24 in); the talk as one animated story, [`talk/story.pptx`](talk/story.pptx) (also [`story.mp4`](talk/story.mp4) and [`story.pdf`](talk/story.pdf); `talk/plates.py` and `talk/mazes.py` for the 3-D shots, `talk/scenes.py`, then `talk/deck.py`), and as editable slides, [`talk/talk.pptx`](talk/talk.pptx) (`talk/build.py`). The poster is built by `poster/build.py`.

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
(cd proofs && lake build) && (cd proofs_ml && lake exe cache get && lake build)   # Lean 4: the paper's 11 theorems, 5 on the search and the smell (Explore.lean), 2 on the solved level (Tu93.lean); no sorry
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
| search for far goals: rerun and score | `python tools/explorer.py run W`, then `analyse` | P1–P4 `true` |
| one life, eight goals: rerun and score | `python tools/life_explorer.py run W`, then `analyse` | P1–P4 `true` |
| the eye on real photographs (needs the TUM sequence) | `python tools/eye_on_photos.py prep`, then `run` | P1–P4 `true` |
| map-damage study: rerun and score | `bun tools/lesion_study.mjs test`, then `python tools/lesion_analysis.py` | P1–P4 `True` |
| frozen agents vs their records | `bun site/test/frozen.mjs REF.json` (`{arm: {seed: successes/30}}`) | CI through 0 |
| never-seen rooms leak nothing | `bun site/test/leakage.mjs` | cue rows identical (`0.00e+0`) |
| path length, move budget | `bun site/test/efficiency.mjs` | `… 14 (budget 45)` |
| why agents loop (stage-8 diagnosis) | `bun site/test/loops.mjs` | trapped %, bumps per kind |
| the page in a browser | `bun tools/serve.ts site 8001 & bun site/test/browser.mjs http://localhost:8001/` | `errors: []` |
| fly section in a browser: video, eyes, wall neurons in step | `bun site/test/fly_browser.mjs http://localhost:8000/` | `fly section live ok` |
| the page on a phone (390 px), *Your turn* by taps | `bun tools/serve.ts site 8001 & bun site/test/mobile.mjs http://localhost:8001/` | `overflowing elements: []`, `"success":true` |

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
- **Fly body and brain:** the figures behind the page and the poster are drawn from [NeuroMechFly](https://doi.org/10.1038/s41592-024-02497-y) and from neuron positions of the FlyWire v783 release ([Schlegel et al., *Nature* 2024](https://doi.org/10.1038/s41586-024-07686-5)) by `tools/build_haze.py`; the table itself is not redistributed.
- **Upstream, on request:** [unpaired-rosetta](https://github.com/dominik-schnaus/unpaired-rosetta) (`fdfad84`, MIT); [MICrONS foundation model](https://doi.org/10.1038/s41586-025-08829-y) predictions (supplement only).

```bibtex
@inproceedings{hakami2027samestates,
  title     = {Same States, Different Choices: Human Decisions Improve Same-Goal Maze Transfer and Shape Forgetting and Vision--Language--Action Geometry},
  author    = {Hakami, Muhammad Y.},
  booktitle = {WACV Workshops (Vision4Neuro)}, year = {2027}}
```
