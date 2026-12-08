"""Single source of truth for every file location in the project.

All pipeline code imports paths from here instead of building relative paths,
so scripts behave the same no matter which directory they are launched from.

Position keys used throughout the project:
    cb, s, lb, edge, dt, ot, iol, qb, wr, te, rb
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ── Data ─────────────────────────────────────────────────────────────────────
DATA = ROOT / "data"
RAW = DATA / "raw"

# Combine / athletic testing
COMBINE_DIR = RAW / "combine"
COMBINE_HISTORICAL = COMBINE_DIR / "nfl_combine_2010_to_2023.csv"
COMBINE_2025 = COMBINE_DIR / "combine_2025_master.csv"
COMBINE_2025_LB = COMBINE_DIR / "combine_2025_lb.csv"
COMBINE_2026_DIR = COMBINE_DIR / "2026"


def combine_2026(group: str) -> Path:
    """2026 combine results by group: dbs, dl, lbs, ol, qbs, rbs, tes, wrs."""
    return COMBINE_2026_DIR / f"combine_2026_{group}.csv"


# Draft results
DRAFT_DIR = RAW / "draft"
DRAFT_PICKS_2025 = DRAFT_DIR / "draft_picks_2025.csv"


def public_board_2024(sheet: str) -> Path:
    """2024 public draft board sheet: big_board, qb, rb, wr, te, ot, og, c, lb, cb, s."""
    return DRAFT_DIR / f"public_board_2024_{sheet}.csv"


# Relative Athletic Score
RAS = RAW / "ras" / "ras.csv"
RAS_2026 = RAW / "ras" / "ras_2026.csv"

# MockDraftable arm lengths (written by nfl_draft.ingest.arm_length_<pos>)
MOCKDRAFTABLE_DIR = RAW / "mockdraftable"


def arm_length(pos: str) -> Path:
    return MOCKDRAFTABLE_DIR / f"arm_length_{pos}.csv"


# PFF college season summaries (licensed data, not committed to git)
PFF_DIR = RAW / "pff"


def pff(category: str) -> Path:
    """PFF category folder, e.g. Pass_Rush, Run_Defense, Pass_Coverage, Passing."""
    return PFF_DIR / category


# Team-specific inputs
TEAM_DIR = RAW / "team"
COMMANDERS_MEETINGS_2026 = TEAM_DIR / "commanders_meetings_2026.json"

# Curated prospect lists per class (2026 lists are enriched in place by cleaning)
PROSPECTS_DIR = DATA / "prospects"


def prospects(pos: str, year: int) -> Path:
    return PROSPECTS_DIR / f"{pos}_drafted_{year}.csv"


# Model-ready datasets and outputs
PROCESSED = DATA / "processed"
TRAINING_DIR = PROCESSED / "training"
TESTING_DIR = PROCESSED / "testing"
PREDICTIONS_DIR = PROCESSED / "predictions"
BIG_BOARDS_DIR = PROCESSED / "big_boards"
LEGACY_DIR = PROCESSED / "legacy"


def training(pos: str) -> Path:
    return TRAINING_DIR / f"{pos}_training.csv"


def testing(pos: str) -> Path:
    return TESTING_DIR / f"{pos}_testing.csv"


def predictions(pos: str, year: int = 2026) -> Path:
    return PREDICTIONS_DIR / f"{pos}_{year}_predictions.csv"


def big_board(year: int) -> Path:
    return BIG_BOARDS_DIR / f"big_board_{year}_detailed.csv"


# ── Outputs ──────────────────────────────────────────────────────────────────
REPORTS = ROOT / "reports"
MODEL_PERFORMANCE = REPORTS / "model_performance.txt"
LOGS = ROOT / "logs"
