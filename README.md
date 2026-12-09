# NFL Draft Prospect Evaluation System

*DS 5760 NoSQL for Modern Data Science Applications, final project · Nathan Grey*

## Project pitch

**Scouting the NFL Draft with MongoDB.** Draft evaluation data usually lives in scattered spreadsheets: combine results in one file, college stats in another, model projections somewhere else. I consolidated 16 draft classes into MongoDB: 5,779 prospects, 114,072 PFF college player-seasons and 3,473 draft picks. Each prospect is one document whose nested fields change by position. A Dash web app serves a filterable big board and a page for every player: measurables with position percentiles, college production, PFF grades by season and athletic comps. Biggest lesson: a `$jsonSchema` validator is a data-quality tool. On the first load it caught 450 mislabeled draft records and a 2-pound wide receiver.

![Big Board: one draft class, filterable by position, player and school](docs/img/board.png)
![Player page: measurables with position percentiles, production, PFF career and comps](docs/img/player.png)

> **Sharing permission:** I agree that this pitch and its screenshots may be shared with future DS 5760 students.

## Run it

Requires Docker.

```bash
docker compose up --build        # → http://localhost:8050
```

| Service | What it does |
|---|---|
| `mongo` | MongoDB 7.0 with a persistent `mongo-data` volume (port 27017) |
| `loader` | One-shot job, `python -m nfl_draft.db.load`: builds the 3 collections from `./data`, applies the schema validator and creates indexes, then exits |
| `app` | Dash web UI on port 8050. It starts only after the loader exits successfully. |

If port 8050 is taken, run `APP_PORT=8051 docker compose up --build`. To rebuild the database after changing data, run `docker compose run --rm loader`.

**Without Docker:** start any MongoDB on `localhost:27017`, then:

```bash
pip install -r requirements.txt
python -m nfl_draft.db.load     # build the database (MONGO_URI / MONGO_DB env vars to override)
python -m nfl_draft.db.demo     # run all 10 queries → reports/query_demos.md
python -m nfl_draft.app         # web UI → http://localhost:8050
```

**About the PFF data:** the PFF college season exports (`data/raw/pff/`) are licensed and are not in this repository. With them, the loader builds `player_seasons` (114,072 documents). Without them, it skips that collection and still loads 5,779 prospects and 3,473 draft results. Every query works; only the season-history chart on the profile page is empty.

## Why MongoDB

- **The schema varies by position.** An EDGE rusher's college production is pass-rush win rate and pressures; a wide receiver's is yards per route run and drop rate; an offensive tackle's is pressures allowed. In MongoDB each prospect carries only the fields that apply to him in a nested `production` sub-document. A relational table would need roughly 70 mostly-null columns, or one table per position.
- **Missing data stays missing.** Many prospects skip combine drills. Unmeasured fields are omitted, not stored as null, so `$avg` and range filters see only real measurements.
- **The queries are ad hoc.** Scouting questions change constantly: filter by weight and 40 time, rank by RAS, aggregate by class. MongoDB's indexes and aggregation pipeline answer these directly. **Cassandra** was the main alternative. It models tables around known queries, so every new filter combination would need another denormalized table, and it has no general aggregation or join. **Neo4j** fits relationship traversal, but this data is mostly attribute filtering and aggregation.

## Data model

Three collections, linked by keys:

```
prospects ──pff_player_id──► player_seasons      (1 : many, season history)
    ▲
    └──prospect_id── draft_results              (draft log; 2025 includes NFL team)
```

**`prospects`** has one document per player per draft class, 2010–2026 (`_id` = `malik-nabers-2024`):

```json
{
  "_id": "malik-nabers-2024", "name": "Malik Nabers", "school": "LSU",
  "position": "WR", "pos_group": "WR", "draft_year": 2024,
  "measurements": { "height_in": 72.25, "weight_lb": 199 },
  "athletic":     { "forty": 4.38, "vertical": 42, "broad_jump": 129, "bench": 15, "ras": 9.67 },
  "production":   { "yprr": 3.64, "drop_rate": 5.3, "contested_catch_rate": 45.5, "...": "position-specific" },
  "prediction":   { "predicted_round": 1.0, "board_rank": 1, "model": "ridge_v1" },
  "draft":        { "drafted": true, "round": 1, "pick": 6 },
  "pff_player_id": 146759
}
```

**`player_seasons`** has one document per PFF player-season, 2014–2025 (`_id` = `146759-2023`), with one nested sub-document per stat category the player recorded: `stats.passing`, `rushing`, `receiving`, `pass_blocking`, `run_blocking`, `pass_rush`, `run_defense`, `coverage`.

**`draft_results`** has one document per selection (`_id` = `2025-001`): year, round, pick, player, school and `prospect_id`. The 2025 entries also carry the NFL team.

**Design decisions**

- **Embed what is read together.** Measurements, athletic testing, production and the prediction are embedded in the prospect. Season history is referenced instead: it can run 1–6 documents per player, and it is joined with `$lookup` only when a profile is opened.
- **Denormalize the draft outcome.** `prospects.draft` duplicates the key fields of `draft_results`, so filters like "drafted players with RAS ≥ 9" need no join. `draft_results` remains the canonical draft log for joins and per-pick queries.
- **Validate on write.** A `$jsonSchema` validator (`nfl_draft/db/load.py`) enforces required fields, the position-group enum and plausible ranges for weight, 40 time, RAS and round. Before insert, the loader quarantines out-of-range values: it removes the field and records the reason in `data_issues`, so one bad value doesn't drop the whole player.
- **Indexes** (all created by the loader):
  - `prospects`: compound `(draft_year, pos_group)`; `(pos_group, draft_year, athletic.ras desc)` for RAS rankings; `(draft_year, prediction.predicted_round)`; single-field indexes on `name_norm`, `school`, `measurements.weight_lb` and `athletic.forty`; a sparse index on `pff_player_id`; a text index on name and school.
  - `player_seasons`: `(pff_player_id, season)` and `(season, position)`.
  - `draft_results`: `(draft_year, round)`, `prospect_id` and `school`.

**Data curation** (`nfl_draft/db/load.py`)

- 4,741 historical combine records (2010–2023) are merged with the cleaned model datasets (2015–2026), which add arm length, speed scores, RAS and PFF production.
- RAS is back-filled for 632 more prospects from the 19k-row RAS table, matched by name and year, with school as the tie-breaker.
- PFF exports (96 files, about 390k rows across 8 categories) are merged into one document per player-season, keyed on PFF's `player_id`.
- 3,606 of 4,135 prospects from 2015 on are linked to their PFF history. The rule: same normalized name, a season within the 6 years before the draft, and school to break ties.
- Data issues found and handled:
  - The model datasets encode "undrafted" as round 8. The loader converts this to `drafted: false`.
  - The 2026 files contain pre-draft projected picks, not results, so they are not loaded as draft results.
  - 34 out-of-range measurements were quarantined.

## Queries

All 13 queries are in `nfl_draft/db/queries.py` (1–10 are the core set; 11–13 were added for the web UI). Every UI panel can show the exact query it ran ("View MongoDB query"). Run `python -m nfl_draft.db.demo` to execute each query and write its code and output to **[reports/query_demos.md](reports/query_demos.md)**.

| # | Query | Type | MongoDB features |
|---|---|---|---|
| 1 | Find prospects by name, school, position or class | search | `find`, case-insensitive `$regex`, equality |
| 2 | Prospects within weight / 40-yard / RAS intervals | range | `$gte`/`$lte` on nested fields |
| 3 | Highest-RAS prospects at a position and class | ranking | `sort` + `limit` on a compound index |
| 4 | Average 40 time and weight by position and class | aggregation | `$group`, `$avg`, `$cond` |
| 5 | EDGE prospects above a pass-rush win-rate cutoff | range | range on a position-specific nested field |
| 6 | Prospect counts by position across classes | aggregation | `$group`, `$sum` (rendered as a heatmap) |
| 7 | Top 20 earliest predicted rounds in a class | ranking | sort on `prediction.predicted_round` |
| 8 | Player profile with season-by-season history | search / time-based | `$lookup` with a sub-pipeline sorted by season |
| 9 | Model accuracy: predicted vs actual round | aggregation (join) | `$lookup`, `$unwind`, `$abs`, `$group` |
| 10 | Schools ranked by early-round picks | aggregation / ranking | `$group`, `$addToSet`, `$sort`, `$limit` |
| 11 | A player's percentile at his position (player page) | aggregation | one `$group` pass with `$cond`/`$isNumber` counts, `$project` math |
| 12 | Closest athletic comps (player page) | aggregation / ranking | `$group` with `$avg`/`$stdDevSamp`, then `$addFields` z-score gaps, `$filter`, `$sqrt`, `$sort`, `$limit` |
| 13 | Predicted vs actual round per player (Model Evaluation page) | aggregation | `$match` on class, position and drafted, `$project` of nested fields, `$sort` |

## Extension: web UI

A Dash and Plotly app (`nfl_draft/app/`) with three pages. Every page reads MongoDB live and has a collapsed **MongoDB query** panel showing the exact `find` or `aggregate` it ran.

| Page | What you can do | MongoDB |
|---|---|---|
| **Big Board** (`/`) | Pick a draft class (2010–2026), filter by position, search by player or school. Ranked by the model's board rank (2024–2026) or by actual pick (older classes), with overall and position rank, combine measurables, RAS, projected round and the actual pick. Click a name to open the player. | `find` on `prospects` with a compound `{draft_year, pos_group}` index and a regex `$or` on name/school |
| **Player** (`/player/<id>`) | Measurables strip with a percentile tier for each (vs every prospect at the position, 2010–2026); projected round, draft result vs projection, RAS; athletic percentile chart; final-season production tiles; PFF grades by season and a season stat table; the six closest athletic comps from drafted classes. | `find` for the prospect; `$group` percentile ranks (measurables and production); `find` on `player_seasons` for grades; `$lookup` (Q8) for the season table; two aggregations for comps |
| **Model Evaluation** (`/model`) | Pick a position (or all) and see a scatter of predicted round (y) against actual draft round (x) for the 2024 and 2025 classes, with a perfect-prediction diagonal, the player count, mean absolute error and the share within one round. | `aggregate` on `prospects`: `$match` on class, position and drafted, `$project` of predicted and actual round |

On the player page, every visualization has its own query panel, and a **Show MongoDB queries** switch opens them all at once for presenting. The percentile tiers (one `$group` pass of below/equal counts) and the athletic comps (a `$group` for mean and SD, then z-score distance, `$sort` and `$limit`) are computed inside MongoDB. The top bar has a type-ahead player search across all 5,779 prospects. The other query types (range, ranking, aggregation, model-accuracy join) are demonstrated with code and output in [reports/query_demos.md](reports/query_demos.md).

## Repository layout (final project files)

```
docker-compose.yml, Dockerfile, requirements-app.txt
nfl_draft/db/        connection.py, normalize.py, load.py, queries.py, demo.py
nfl_draft/app/       dashboard.py (shell + routing), board.py, player.py, theme.py, assets/ (style.css, nfl-logo.svg)
reports/query_demos.md   query demonstrations (code + output)
docs/img/            screenshots
```

## Data sources

- **NFL Combine:** historical results 2010–2023; 2025 combine (GabrielGTB); 2026 combine (@JordanSportGuy).
- **RAS:** Relative Athletic Score by Kent Lee Platte (ras.football).
- **PFF:** college season summaries, 2014–2025 (pff.com). Licensed and not redistributed.
- **MockDraftable:** arm length.
- **Draft results:** 2024 public draft board; 2025 draft picks.

This is a student project and is not affiliated with or endorsed by the National Football League. The NFL shield in the web UI (`nfl_draft/app/assets/nfl-logo.svg`, from its English Wikipedia file page) is a trademark of the NFL, used here only to identify the subject.

---

## Underlying project: draft-round projection models

The predictions in the database come from the position-specific models below. They were built before this course and reused here.

Position-specific regression models that predict the round an NFL Draft prospect will be selected in, from athletic testing (combine, RAS, arm length) and PFF college production. The models are trained on the 2015–2023 classes, validated on the 2024 and 2025 drafts, and used to build a 2026 big board.

### Quick start

```bash
pip install -r requirements.txt
pip install -e .                      # makes `nfl_draft` importable from anywhere (optional)

python -m nfl_draft.pipeline          # clean every position → patch RAS → build big boards
```

Run all commands from the repository root. The pipeline also takes `--positions qb wr` (re-clean a subset) and `--skip-cleaning` (rebuild boards only).

> The raw PFF season files in `data/raw/pff/` are licensed and not committed. Cleaning requires them locally; building the big board (`--skip-cleaning`) does not.

### Pipeline

```
raw data ──► nfl_draft.cleaning.<pos> ──► nfl_draft.qa.patch_ras_2026 ──► nfl_draft.modeling.big_board
             training / testing sets       fills 2026 RAS scores            Ridge model per position
             + enriched 2026 prospects                                      → big boards + metrics
```

| Step | Module | Output |
|---|---|---|
| 1. Clean | `nfl_draft.cleaning.{cb,s,lb,edge,dt,ot,iol,qb,wr,te,rb}` | `data/processed/training/`, `data/processed/testing/`, `data/prospects/*_drafted_2026.csv` |
| 2. Patch RAS | `nfl_draft.qa.patch_ras_2026` | 2026 RAS filled into the files above |
| 3. Model + board | `nfl_draft.modeling.big_board` | `data/processed/big_boards/big_board_{2024,2025,2026}_detailed.csv`, `reports/model_performance.txt` |

Each step can also be run on its own, e.g. `python -m nfl_draft.cleaning.qb`.

**Data acquisition** (network access, run manually): `python -m nfl_draft.ingest.arm_length_<pos>` scrapes MockDraftable arm lengths into `data/raw/mockdraftable/`.

**QA scripts** in `nfl_draft/qa/` audit RAS and PFF name/school matching (`verify_ras_dt_edge`, `verify_lb_pff_ras`).

### Model

- **Algorithm:** Ridge regression (α = 1.0), with KNN imputation (k = 10) and standard scaling, one model per position.
- **Target:** draft round 1–7, with 8 = undrafted.
- **Features:** combine measurements, speed/explosive/agility scores, RAS, arm length, Power-4 flag, position-specific PFF metrics (e.g. pass-rush win rate, yards per route run, EPA), and `contains_*` missing-data indicators.
- **Split:** train 2015–2023; holdout 2024 and 2025 drafted players.

| Pos | Features | Train n | Train MAE | Train R² | 2024 MAE / within 1 round | 2025 MAE / within 1 round |
|---|---|---|---|---|---|---|
| CB | 21 | 312 | 1.85 | 0.27 | 1.35 / 55.6% | 1.67 / 52.6% |
| S | 28 | 191 | 1.50 | 0.43 | 1.78 / 38.1% | 1.63 / 64.7% |
| LB | 27 | 327 | 1.58 | 0.42 | 1.54 / 57.1% | 1.44 / 57.1% |
| ED | 14 | 240 | 1.54 | 0.47 | 1.06 / 72.2% | 1.21 / 78.6% |
| DT | 14 | 154 | 1.36 | 0.56 | 1.23 / 69.2% | 1.73 / 36.4% |
| OT | 16 | 190 | 1.78 | 0.34 | 2.04 / 32.1% | 1.41 / 55.6% |
| IOL | 15 | 161 | 1.89 | 0.21 | 1.54 / 50.0% | 2.06 / 41.7% |
| QB | 16 | 148 | 1.88 | 0.34 | 1.45 / 54.5% | 2.14 / 36.4% |
| WR | 24 | 444 | 1.46 | 0.46 | 1.56 / 54.3% | 1.38 / 57.1% |
| TE | 25 | 181 | 1.54 | 0.41 | 1.56 / 41.7% | 1.49 / 50.0% |
| RB | 16 | 275 | 1.28 | 0.52 | 1.42 / 55.6% | 1.22 / 69.6% |

Full metrics and top coefficients: [`reports/model_performance.txt`](reports/model_performance.txt).

### Repository layout

```
├── nfl_draft/                  Python package: all pipeline code
│   ├── paths.py                every file location, defined once
│   ├── pipeline.py             end-to-end runner
│   ├── cleaning/               one module per position
│   ├── ingest/                 MockDraftable scrapers, 2025 draft-pick builder
│   ├── modeling/big_board.py   model training, evaluation and big boards
│   └── qa/                     RAS patching and data-matching audits
├── notebooks/
│   ├── round_regression/       per-position model development (writes data/processed/predictions/)
│   ├── big_board_2026.ipynb    combines notebook predictions into one board
│   └── archive/                earlier XGBoost/classification experiments (not maintained)
├── data/
│   ├── raw/                    source data, never modified by hand
│   │   ├── combine/            2010–2023 history, 2025 and 2026 combine results
│   │   ├── draft/              2024 public board sheets, 2025 draft picks
│   │   ├── ras/                Relative Athletic Scores (all years + 2026 pull)
│   │   ├── mockdraftable/      scraped arm lengths
│   │   ├── pff/                PFF college season summaries (local only)
│   │   └── team/               Commanders 2026 pre-draft meetings
│   ├── prospects/              curated class lists, {pos}_drafted_{year}.csv
│   └── processed/
│       ├── training/           2015–2023 model-ready sets
│       ├── testing/            2024–2026 model-ready sets
│       ├── predictions/        2026 predictions from the notebooks
│       ├── big_boards/         final boards with predicted round + all inputs
│       └── legacy/             inputs to the archived notebooks
├── reports/                    model metrics, data issues, Commanders 2026 board (HTML)
└── references/                 PFF draft guides and big boards (PDF, local only)
```

Position keys: `cb s lb edge dt ot iol qb wr te rb`. All paths come from `nfl_draft/paths.py`. Import it rather than hardcoding paths:

```python
from nfl_draft import paths
import pandas as pd

board = pd.read_csv(paths.big_board(2026))
wr_train = pd.read_csv(paths.training("wr"))
```


### Notes

- `data/prospects/*_drafted_2026.csv` files are both input and output: cleaning enriches them in place.
- The `contains_*` columns flag whether a feature was observed before imputation.
- `reports/players_with_issues.csv` lists prospects with no matching PFF data.
