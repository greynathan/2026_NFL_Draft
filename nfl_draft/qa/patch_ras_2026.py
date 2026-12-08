"""
patch_ras_2026.py

1. Appends ras_2026.csv into ras.csv (dropping the ALLTIME column).
2. Patches RAS into every 2026 position file using name + college + year matching.
3. Run with: python -m nfl_draft.qa.patch_ras_2026, then re-run the big board
   (python -m nfl_draft.modeling.big_board).
"""
import os
import re
import csv

from nfl_draft import paths

# ── 1. Append 2026 RAS rows into ras.csv ─────────────────────────────────────

ras_main = paths.RAS
ras_2026 = paths.RAS_2026

with open(ras_main, encoding="utf-8-sig") as f:
    existing = list(csv.DictReader(f))

with open(ras_2026, encoding="utf-8-sig") as f:
    new_rows = list(csv.DictReader(f))

# Check no 2026 rows already exist
already_2026 = sum(1 for r in existing if str(r.get("Year","")).strip() == "2026")
if already_2026:
    print(f"ras.csv already has {already_2026} rows for 2026 — skipping append.")
else:
    keep_cols = ["Link", "Name", "Pos", "Year", "College", "RAS"]
    with open(ras_main, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keep_cols)
        for row in new_rows:
            writer.writerow({k: row.get(k, "") for k in keep_cols})
    print(f"Appended {len(new_rows)} rows to ras.csv")

# ── 2. Load full RAS lookup (all years now including 2026) ───────────────────

with open(ras_main, encoding="utf-8-sig") as f:
    ras_all = list(csv.DictReader(f))

def normalize_name(name):
    s = str(name).strip().upper()
    s = re.sub(r"\s+(IV|III|II|JR|SR|JR\.|SR\.)$", "", s)
    s = re.sub(r"[.'\",\-]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

SCHOOL_ALIAS = {
    "Miami (FL)": "Miami", "Miami": "Miami", "Miami (Ohio)": "Miami (OH)",
    "Southern California": "USC", "USC": "USC", "UCLA": "UCLA",
    "Central Florida": "UCF", "UCF": "UCF", "Brigham Young": "BYU", "BYU": "BYU",
    "Ole Miss": "Mississippi", "Mississippi": "Mississippi",
    "Ohio St.": "Ohio State", "Ohio State": "Ohio State",
    "Florida St.": "Florida State", "Florida State": "Florida State",
    "Oklahoma St.": "Oklahoma State", "Oklahoma State": "Oklahoma State", "Oklahoma": "Oklahoma",
    "Penn St.": "Penn State", "Penn State": "Penn State",
    "Michigan St.": "Michigan State", "Michigan State": "Michigan State",
    "North Carolina State": "North Carolina State", "NC State": "North Carolina State",
    "North Carolina St.": "North Carolina State",
    "Virginia Tech": "Virginia Tech", "Texas State": "Texas State",
    "Louisiana Tech": "Louisiana Tech", "Louisiana State": "LSU", "LSU": "LSU",
    "TCU": "TCU", "Texas Christian": "TCU",
    "Boston Col.": "Boston College", "Boston College": "Boston College",
    "Washington State": "Washington State", "Washington St.": "Washington State",
    "Oregon St.": "Oregon State", "Oregon State": "Oregon State",
    "Kansas St.": "Kansas State", "Kansas State": "Kansas State",
    "Iowa St.": "Iowa State", "Iowa State": "Iowa State",
    "Arizona St.": "Arizona State", "Arizona State": "Arizona State",
    "Mississippi St.": "Mississippi State", "Mississippi State": "Mississippi State",
    "West Virginia": "West Virginia",
    "San Diego St.": "San Diego State", "San Diego State": "San Diego State",
    "San Jose St.": "San Jose State", "San Jose State": "San Jose State",
    "Colorado State": "Colorado State", "Colorado St.": "Colorado State",
    "Appalachian State": "Appalachian State", "Appalachian St.": "Appalachian State",
    "App St.": "Appalachian State",
    "Florida Atlantic": "Florida Atlantic",
    "Texas-San Antonio": "Texas-San Antonio", "UTSA": "Texas-San Antonio",
    "Toledo": "Toledo", "Georgia Southern": "Georgia Southern",
    "Kentucky": "Kentucky", "Northwestern": "Northwestern",
    "Alabama-Birmingham": "UAB", "UAB": "UAB",
    "Tenn-Chattanooga": "Chattanooga",
    "Montana St.": "Montana State", "Montana State": "Montana State",
    "Georgia Tech": "Georgia Tech", "North Carolina": "North Carolina",
    "South Carolina": "South Carolina", "Texas AM": "Texas A&M",
    "La-Monroe": "Louisiana-Monroe", "Louisiana-Monroe": "Louisiana-Monroe",
    "Ball St.": "Ball State", "Ball State": "Ball State",
    "Boise St.": "Boise State", "Boise State": "Boise State",
    "Arkansas St.": "Arkansas State", "Arkansas State": "Arkansas State",
    "Fresno St.": "Fresno State", "Fresno State": "Fresno State",
}

def norm_school(name):
    if not name:
        return name
    return SCHOOL_ALIAS.get(str(name).strip(), str(name).strip())

# Build lookup index: (name_n, college_n, year) -> RAS
ras_index = {}
for row in ras_all:
    name_n = normalize_name(row["Name"])
    college_n = norm_school(row["College"])
    try:
        year = int(row["Year"])
    except (ValueError, TypeError):
        continue
    ras_val = row["RAS"].strip() if row["RAS"] else ""
    if ras_val:
        key = (name_n, college_n, year)
        if key not in ras_index:
            ras_index[key] = ras_val

print(f"RAS index built: {len(ras_index)} entries")

def lookup_ras(player, school, year):
    name_n = normalize_name(player)
    college_n = norm_school(school)
    return ras_index.get((name_n, college_n, year), "")

# ── 3. Patch each 2026 position file ─────────────────────────────────────────

def patch_file(filepath, year_filter=None):
    """
    Read CSV, fill RAS for rows where Year==2026 and RAS is blank.
    year_filter: if set, only patch rows where Year == year_filter.
    """
    with open(filepath, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        f.seek(0)
        fieldnames = csv.DictReader(f).fieldnames

    if "RAS" not in fieldnames:
        print(f"  SKIP (no RAS column): {os.path.basename(filepath)}")
        return

    filled = 0
    for row in rows:
        try:
            row_year = int(float(row.get("Year", 0)))
        except (ValueError, TypeError):
            continue
        if year_filter and row_year != year_filter:
            continue
        if row.get("RAS", "").strip():
            continue  # already has a value
        player = row.get("Player", "")
        school = row.get("School", "")
        val = lookup_ras(player, school, row_year)
        if val:
            row["RAS"] = val
            filled += 1

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total_2026 = sum(1 for r in rows if str(r.get("Year","")).strip() == "2026")
    ras_2026_count = sum(1 for r in rows if str(r.get("Year","")).strip() == "2026" and r.get("RAS","").strip())
    print(f"  {os.path.basename(filepath)}: filled {filled} RAS values "
          f"({ras_2026_count}/{total_2026} 2026 rows now have RAS)")

# Position files with a dedicated 2026 CSV
dedicated_2026 = [
    paths.prospects('cb', 2026),
    paths.prospects('s', 2026),
    paths.prospects('ot', 2026),
    paths.prospects('iol', 2026),
    paths.prospects('dt', 2026),
    paths.prospects('edge', 2026),
    paths.prospects('lb', 2026),
    paths.prospects('rb', 2026),
]

# Testing CSVs that embed 2026 rows (LB, ED, DT, QB, WR, TE, RB also go here)
testing_csvs = [
    paths.testing('lb'),
    paths.testing('edge'),
    paths.testing('dt'),
    paths.testing('qb'),
    paths.testing('wr'),
    paths.testing('te'),
    paths.testing('rb'),
]

print("\nPatching dedicated 2026 files:")
for fp in dedicated_2026:
    if os.path.exists(fp):
        patch_file(fp, year_filter=2026)
    else:
        print(f"  NOT FOUND: {fp}")

print("\nPatching testing CSVs (2026 rows only):")
for fp in testing_csvs:
    if os.path.exists(fp):
        patch_file(fp, year_filter=2026)
    else:
        print(f"  NOT FOUND: {fp}")

print("\nDone. Now re-run: python -m nfl_draft.modeling.big_board")
