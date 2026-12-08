"""Run the full data → model → big board pipeline.

    python -m nfl_draft.pipeline                 # clean all positions, patch RAS, build boards
    python -m nfl_draft.pipeline --positions qb wr
    python -m nfl_draft.pipeline --skip-cleaning # rebuild boards from existing processed data

Steps:
  1. nfl_draft.cleaning.<pos>     → data/processed/{training,testing}/, data/prospects/*_2026.csv
  2. nfl_draft.qa.patch_ras_2026  → fills 2026 RAS scores into the files above
  3. nfl_draft.modeling.big_board → data/processed/big_boards/, reports/model_performance.txt

Each step runs as its own process (the step scripts do their work at import time).
MockDraftable scraping (nfl_draft.ingest) hits the network and is run separately.
"""
import argparse
import subprocess
import sys
import time

from nfl_draft import paths

POSITIONS = ["cb", "s", "lb", "edge", "dt", "ot", "iol", "qb", "wr", "te", "rb"]


def run(module: str) -> None:
    print(f"\n▶ {module}", flush=True)
    start = time.time()
    result = subprocess.run([sys.executable, "-m", module], cwd=paths.ROOT,
                            capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-3000:], result.stderr[-3000:], sep="\n")
        sys.exit(f"✗ {module} failed (exit {result.returncode})")
    print(f"  ✓ done in {time.time() - start:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--positions", nargs="+", choices=POSITIONS, default=POSITIONS,
                        help="positions to re-clean (default: all)")
    parser.add_argument("--skip-cleaning", action="store_true",
                        help="skip cleaning and the RAS patch; only rebuild big boards")
    args = parser.parse_args()

    if not args.skip_cleaning:
        for pos in args.positions:
            run(f"nfl_draft.cleaning.{pos}")
        run("nfl_draft.qa.patch_ras_2026")
    run("nfl_draft.modeling.big_board")
    print(f"\nBig boards → {paths.BIG_BOARDS_DIR.relative_to(paths.ROOT)}/")
    print(f"Model metrics → {paths.MODEL_PERFORMANCE.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
