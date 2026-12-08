"""Build the MongoDB database from the project's CSV data.

    python -m nfl_draft.db.load            # drop and rebuild all collections

Collections
-----------
prospects       one document per player per draft class (2010–2026): identity, nested
                measurements / athletic testing, position-specific college production,
                model prediction and draft outcome. Fields that were never measured are
                omitted rather than stored as null.
player_seasons  one document per PFF player-season (2014–2025), with a nested sub-document
                per stat category (passing, rushing, receiving, blocking, pass rush, ...).
                Built only if the licensed PFF exports exist in data/raw/pff/.
draft_results   one document per draft selection: year, round, pick, team (2025).

Links: prospects.pff_player_id ↔ player_seasons.pff_player_id, and
       draft_results.prospect_id → prospects._id.
"""
import argparse
import math
import time
from collections import defaultdict

import pandas as pd
from pymongo import ASCENDING, DESCENDING, IndexModel, TEXT
from pymongo.errors import BulkWriteError

from nfl_draft import paths
from nfl_draft.db.connection import MONGO_DB, MONGO_URI, get_db
from nfl_draft.db.normalize import (POS_GROUPS, normalize_name, normalize_pff_school,
                                    normalize_school, pos_group, slugify)

POSITION_FILES = {"cb": "CB", "s": "S", "lb": "LB", "edge": "EDGE", "dt": "DT", "ot": "OT",
                  "iol": "IOL", "qb": "QB", "wr": "WR", "te": "TE", "rb": "RB"}

MEASUREMENTS = {"Height": "height_in", "Weight": "weight_lb", "arm_length_inches": "arm_in"}
ATHLETIC = {"40yd": "forty", "Vertical": "vertical", "Broad Jump": "broad_jump", "Bench": "bench",
            "3Cone": "three_cone", "Shuttle": "shuttle", "RAS": "ras", "speed_score": "speed_score",
            "explosive_score": "explosive_score", "agility_score": "agility_score"}
NON_PRODUCTION = set(MEASUREMENTS) | set(ATHLETIC) | {
    "Year", "Player", "Pos", "School", "Drafted", "Round", "Pick", "p4_conference"}

# PFF categories → (folder, file suffix, fields kept per season)
PFF_CATEGORIES = {
    "passing": ("Passing", "passing_summary", [
        "attempts", "completion_percent", "yards", "touchdowns", "interceptions", "ypa", "btt_rate",
        "twp_rate", "avg_depth_of_target", "qb_rating", "epa", "grades_pass", "grades_offense"]),
    "rushing": ("Rushing", "rushing_summary", [
        "attempts", "yards", "touchdowns", "ypa", "yards_after_contact", "yco_attempt",
        "elusive_rating", "breakaway_percent", "avoided_tackles", "fumbles", "grades_run",
        "grades_offense"]),
    "receiving": ("Receiving", "receiving_summary", [
        "targets", "receptions", "yards", "touchdowns", "yprr", "yards_per_reception",
        "caught_percent", "drop_rate", "contested_catch_rate", "avg_depth_of_target",
        "yards_after_catch_per_reception", "slot_rate", "grades_pass_route", "grades_offense"]),
    "pass_blocking": ("Pass_Blocking", "offense_pass_blocking", [
        "snap_counts_pass_block", "pressures_allowed", "sacks_allowed", "hurries_allowed", "pbe",
        "grades_pass_block"]),
    "run_blocking": ("Run_Blocking", "offense_run_blockng", [
        "snap_counts_run_block", "grades_run_block", "gap_grades_run_block", "zone_grades_run_block"]),
    "pass_rush": ("Pass_Rush", "pass_rush_summary", [
        "snap_counts_pass_rush", "total_pressures", "sacks", "hits", "hurries", "pass_rush_win_rate",
        "prp", "true_pass_set_pass_rush_win_rate", "grades_pass_rush_defense"]),
    "run_defense": ("Run_Defense", "run_defense_summary", [
        "snap_counts_run", "tackles", "stops", "stop_percent", "missed_tackle_rate",
        "avg_depth_of_tackle", "forced_fumbles", "grades_run_defense", "grades_defense"]),
    "coverage": ("Pass_Coverage", "defense_coverage_summary", [
        "snap_counts_coverage", "targets", "receptions", "yards", "interceptions", "pass_break_ups",
        "qb_rating_against", "yards_per_coverage_snap", "forced_incompletion_rate",
        "grades_coverage_defense", "grades_defense"]),
}
PFF_SEASONS = range(2014, 2026)

NUM = ["double", "int"]
PROSPECT_SCHEMA = {"$jsonSchema": {
    "bsonType": "object",
    "required": ["name", "name_norm", "school", "pos_group", "draft_year"],
    "properties": {
        "name": {"bsonType": "string"},
        "school": {"bsonType": "string"},
        "pos_group": {"enum": POS_GROUPS},
        "draft_year": {"bsonType": "int", "minimum": 2010, "maximum": 2030},
        "measurements": {"bsonType": "object", "properties": {
            "height_in": {"bsonType": NUM, "minimum": 60, "maximum": 84},
            "weight_lb": {"bsonType": NUM, "minimum": 140, "maximum": 400}}},
        "athletic": {"bsonType": "object", "properties": {
            "forty": {"bsonType": NUM, "minimum": 4.0, "maximum": 6.5},
            "ras": {"bsonType": NUM, "minimum": 0, "maximum": 10}}},
        "prediction": {"bsonType": "object", "properties": {
            "predicted_round": {"bsonType": NUM, "minimum": 1, "maximum": 8}}},
        "draft": {"bsonType": "object", "required": ["drafted"], "properties": {
            "drafted": {"bsonType": "bool"},
            "round": {"bsonType": "int", "minimum": 1, "maximum": 7}}},
    }}}


# ── helpers ──────────────────────────────────────────────────────────────────

def clean(value):
    """Convert pandas/numpy scalars to BSON-friendly Python values; NaN → None."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        if math.isinf(value):
            return None
        return round(value, 4)
    return value


def compact(d):
    """Drop None values so missing measurements stay absent instead of null."""
    return {k: v for k, v in d.items() if v is not None}


def height_to_inches(h):
    """Combine heights are '6-3'; processed sets already store inches."""
    if h is None or (isinstance(h, float) and pd.isna(h)):
        return None
    if isinstance(h, str) and "-" in h:
        ft, inch = h.split("-", 1)
        try:
            return float(ft) * 12 + float(inch)
        except ValueError:
            return None
    try:
        return float(h)
    except (TypeError, ValueError):
        return None


def as_bool(v):
    if isinstance(v, str):
        return v.strip().lower() == "true"
    return bool(v) if v is not None and not pd.isna(v) else None


def as_int(v):
    v = clean(v)
    return int(v) if v is not None else None


# ── prospects ────────────────────────────────────────────────────────────────

def load_processed_rows():
    """Model-ready rows (2015–2026) keyed by (normalized name, draft year)."""
    rows = {}
    for pos, group in POSITION_FILES.items():
        for path in (paths.training(pos), paths.testing(pos)):
            if not path.exists():
                continue
            df = pd.read_csv(path)
            for rec in df.to_dict("records"):
                year = as_int(rec.get("Year"))
                if year is None or not isinstance(rec.get("Player"), str):
                    continue
                key = (normalize_name(rec["Player"]), year)
                prod = {c: clean(v) for c, v in rec.items()
                        if c not in NON_PRODUCTION and not c.startswith("contains_")}
                prod = {c: v for c, v in compact(prod).items() if isinstance(v, (int, float))}
                if key in rows:  # same player in two position files: keep first, merge production
                    rows[key]["production"] = {**prod, **rows[key]["production"]}
                    continue
                rows[key] = {"rec": rec, "pos_group": group, "production": prod}
    return rows


def base_prospect(name, school, position, group, year):
    return {"name": name.strip(), "name_norm": normalize_name(name),
            "school": normalize_school(school) or "Unknown", "position": position,
            "pos_group": group, "draft_year": year, "sources": []}


def apply_measurables(doc, rec):
    meas = compact({"height_in": height_to_inches(rec.get("Height")),
                    "weight_lb": clean(rec.get("Weight")),
                    "arm_in": clean(rec.get("arm_length_inches"))})
    ath = compact({dst: clean(rec.get(src)) for src, dst in ATHLETIC.items()})
    doc.setdefault("measurements", {}).update(meas)
    doc.setdefault("athletic", {}).update(ath)


# Plausible ranges; values outside are removed and recorded in doc["data_issues"]
SANITY = {("measurements", "height_in"): (60, 84), ("measurements", "weight_lb"): (140, 400),
          ("measurements", "arm_in"): (28, 38), ("athletic", "forty"): (4.0, 6.5),
          ("athletic", "vertical"): (15, 50), ("athletic", "broad_jump"): (70, 150),
          ("athletic", "bench"): (0, 55), ("athletic", "three_cone"): (6.0, 9.5),
          ("athletic", "shuttle"): (3.5, 6.0), ("athletic", "ras"): (0, 10)}


def quarantine(doc):
    for (sub, field), (lo, hi) in SANITY.items():
        v = doc.get(sub, {}).get(field)
        if v is not None and not lo <= v <= hi:
            del doc[sub][field]
            doc.setdefault("data_issues", []).append(f"{sub}.{field}={v} outside [{lo}, {hi}]")


LAST_DRAFT_WITH_RESULTS = 2025  # 2026 Round/Pick columns are pre-draft projections, not results


def apply_draft(doc, rec):
    if doc["draft_year"] > LAST_DRAFT_WITH_RESULTS:
        return
    rnd, pick = as_int(rec.get("Round")), as_int(rec.get("Pick"))
    drafted = as_bool(rec.get("Drafted"))
    if rnd is not None and rnd >= 8:  # model datasets encode "undrafted" as round 8
        rnd, pick, drafted = None, None, False
    if rnd is not None:
        doc["draft"] = compact({"drafted": True, "round": rnd, "pick": pick})
    elif drafted is False or (drafted is None and doc["draft_year"] <= 2025 and "draft" not in doc):
        doc["draft"] = {"drafted": False}


def build_prospects():
    processed = load_processed_rows()
    docs = {}

    # 1) Historical combine 2010–2023 (enriched by model-ready rows for 2015–2023)
    combine = pd.read_csv(paths.COMBINE_HISTORICAL)
    for rec in combine.to_dict("records"):
        year, name = as_int(rec["Year"]), rec.get("Player")
        if not isinstance(name, str):
            continue
        key = (normalize_name(name), year)
        extra = processed.pop(key, None)
        group = extra["pos_group"] if extra else pos_group(rec.get("Pos"))
        if group is None:
            continue
        doc = base_prospect(name, rec.get("School"), rec.get("Pos"), group, year)
        doc["sources"].append("combine")
        apply_measurables(doc, rec)
        apply_draft(doc, rec)
        if extra:
            doc["sources"].append("model_dataset")
            apply_measurables(doc, extra["rec"])  # model-ready values win where present
            if extra["production"]:
                doc["production"] = extra["production"]
            if (p4 := clean(extra["rec"].get("p4_conference"))) is not None:
                doc["p4_conference"] = bool(p4)
        docs.setdefault(key, doc)

    # 2) 2024–2026 classes (and any model rows not in the combine file)
    for key, extra in processed.items():
        rec = extra["rec"]
        doc = base_prospect(rec["Player"], rec.get("School"), rec.get("Pos"), extra["pos_group"], key[1])
        doc["sources"].append("model_dataset")
        apply_measurables(doc, rec)
        apply_draft(doc, rec)
        if extra["production"]:
            doc["production"] = extra["production"]
        if (p4 := clean(rec.get("p4_conference"))) is not None:
            doc["p4_conference"] = bool(p4)
        docs.setdefault(key, doc)

    # 3) Fill missing RAS from the full RAS table (name + year, school as tie-breaker)
    ras = pd.read_csv(paths.RAS, usecols=["Name", "Year", "College", "RAS"])
    ras_index = defaultdict(list)
    for r in ras.to_dict("records"):
        y, v = as_int(r["Year"]), clean(r["RAS"])
        if y is not None and isinstance(v, (int, float)) and isinstance(r["Name"], str):
            ras_index[(normalize_name(r["Name"]), y)].append((normalize_school(r["College"]), v))
    ras_filled = 0
    for key, doc in docs.items():
        if "ras" in doc.get("athletic", {}) or key not in ras_index:
            continue
        cands = ras_index[key]
        match = cands if len(cands) == 1 else [c for c in cands if c[0] == doc["school"]]
        if len(match) == 1:
            doc["athletic"]["ras"] = match[0][1]
            ras_filled += 1

    # 4) Model predictions from the big boards (2024–2026)
    for year in (2024, 2025, 2026):
        path = paths.big_board(year)
        if not path.exists():
            continue
        for r in pd.read_csv(path).to_dict("records"):
            doc = docs.get((normalize_name(r["Player"]), year))
            if doc is None:
                continue
            doc["prediction"] = compact({"predicted_round": clean(r["predicted_round"]),
                                         "board_rank": as_int(r.get("rank")),
                                         "model": "ridge_v1"})
            if (as_int(r.get("actual_round")) or 99) <= 7:
                doc["draft"] = compact({"drafted": True, "round": as_int(r["actual_round"]),
                                        "pick": as_int(r.get("actual_pick"))})

    # Assign stable, readable ids
    seen = set()
    for doc in docs.values():
        _id = f"{slugify(doc['name'])}-{doc['draft_year']}"
        if _id in seen:
            _id = f"{slugify(doc['name'])}-{slugify(doc['school'])}-{doc['draft_year']}"
        seen.add(_id)
        doc["_id"] = _id
        quarantine(doc)
        for sub in ("measurements", "athletic"):
            if not doc.get(sub):
                doc.pop(sub, None)
    issues = sum(1 for d in docs.values() if "data_issues" in d)
    print(f"  prospects: {len(docs):,} (RAS back-filled for {ras_filled}; "
          f"{issues} with out-of-range values quarantined)")
    return docs


# ── draft results ────────────────────────────────────────────────────────────

def build_draft_results(prospects):
    results = {}
    for doc in prospects.values():
        d = doc.get("draft") or {}
        if not d.get("drafted"):
            continue
        _id = f"{doc['draft_year']}-{d['pick']:03d}" if d.get("pick") else f"{doc['draft_year']}-{doc['_id']}"
        results.setdefault(_id, compact({
            "_id": _id, "draft_year": doc["draft_year"], "round": d.get("round"), "pick": d.get("pick"),
            "player": doc["name"], "position": doc["position"], "pos_group": doc["pos_group"],
            "school": doc["school"], "prospect_id": doc["_id"]}))

    # 2025: full draft log with NFL team
    by_name = {(doc["name_norm"], doc["draft_year"]): doc for doc in prospects.values()}
    for r in pd.read_csv(paths.DRAFT_PICKS_2025).to_dict("records"):
        pick, rnd = as_int(r["Pick"]), as_int(r["Rnd"])
        doc = by_name.get((normalize_name(r["Player"]), 2025))
        _id = f"2025-{pick:03d}"
        entry = results.get(_id, {"_id": _id, "draft_year": 2025, "round": rnd, "pick": pick})
        entry.update(compact({"team": clean(r["Tm"]), "player": r["Player"], "position": r["Pos"],
                              "pos_group": pos_group(r["Pos"]), "school": normalize_school(r["School"]),
                              "prospect_id": doc["_id"] if doc else None}))
        results[_id] = entry
        if doc is not None:
            doc["draft"] = compact({"drafted": True, "round": rnd, "pick": pick, "team": clean(r["Tm"])})
    print(f"  draft_results: {len(results):,}")
    return list(results.values())


# ── player seasons (PFF) ─────────────────────────────────────────────────────

def build_player_seasons():
    seasons = {}
    files = 0
    for cat, (folder, suffix, fields) in PFF_CATEGORIES.items():
        for year in PFF_SEASONS:
            path = paths.pff(folder) / f"{year}_{suffix}.csv"
            if not path.exists():
                continue
            files += 1
            df = pd.read_csv(path)
            keep = ["player", "player_id", "position", "team_name", "player_game_count"] + \
                   [f for f in fields if f in df.columns]
            for r in df[keep].to_dict("records"):
                pid = as_int(r["player_id"])
                if pid is None:
                    continue
                _id = f"{pid}-{year}"
                doc = seasons.get(_id)
                if doc is None:
                    doc = seasons[_id] = compact({
                        "_id": _id, "pff_player_id": pid, "season": year, "player": r["player"],
                        "name_norm": normalize_name(r["player"]), "team": clean(r["team_name"]),
                        "school": normalize_pff_school(r["team_name"]), "position": clean(r["position"]),
                        "games": as_int(r["player_game_count"]), "stats": {}})
                doc["games"] = max(doc.get("games") or 0, as_int(r["player_game_count"]) or 0)
                stats = compact({f: clean(r[f]) for f in fields if f in r})
                if stats:
                    doc["stats"][cat] = stats
    print(f"  player_seasons: {len(seasons):,} from {files} PFF files")
    return seasons


def link_prospects_to_seasons(prospects, seasons):
    """Attach pff_player_id to prospects: same name, season in the 6 years before the draft,
    school used to break ties."""
    by_name = defaultdict(lambda: defaultdict(lambda: {"seasons": set(), "schools": set()}))
    for s in seasons.values():
        entry = by_name[s["name_norm"]][s["pff_player_id"]]
        entry["seasons"].add(s["season"])
        entry["schools"].add(s.get("school"))
    linked = 0
    pid_to_prospect = {}
    for doc in prospects.values():
        cands = {pid: e for pid, e in by_name.get(doc["name_norm"], {}).items()
                 if any(doc["draft_year"] - 6 <= y < doc["draft_year"] for y in e["seasons"])}
        if len(cands) > 1:
            cands = {pid: e for pid, e in cands.items() if doc["school"] in e["schools"]}
        if len(cands) == 1:
            pid = next(iter(cands))
            doc["pff_player_id"] = pid
            pid_to_prospect[pid] = doc["_id"]
            linked += 1
    for s in seasons.values():
        if s["pff_player_id"] in pid_to_prospect:
            s["prospect_id"] = pid_to_prospect[s["pff_player_id"]]
    eligible = sum(1 for d in prospects.values() if d["draft_year"] >= 2015)
    print(f"  linked {linked:,} of {eligible:,} prospects (2015+) to PFF season history")


# ── write ────────────────────────────────────────────────────────────────────

def insert(db, name, docs, validator=None):
    db.drop_collection(name)
    db.create_collection(name, **({"validator": validator, "validationLevel": "strict",
                                   "validationAction": "error"} if validator else {}))
    rejected = 0
    for i in range(0, len(docs), 5000):
        try:
            db[name].insert_many(docs[i:i + 5000], ordered=False)
        except BulkWriteError as e:
            errs = e.details["writeErrors"]
            rejected += len(errs)
            for err in errs[:3]:
                print(f"    rejected {err['op'].get('_id')}: {err.get('errInfo', err['errmsg'])}")
    print(f"  wrote {db[name].count_documents({}):,} → {name}" + (f" ({rejected} rejected)" if rejected else ""))


def create_indexes(db):
    db.prospects.create_indexes([
        IndexModel([("draft_year", ASCENDING), ("pos_group", ASCENDING)]),
        IndexModel([("pos_group", ASCENDING), ("draft_year", ASCENDING), ("athletic.ras", DESCENDING)]),
        IndexModel([("draft_year", ASCENDING), ("prediction.predicted_round", ASCENDING)]),
        IndexModel([("name_norm", ASCENDING)]),
        IndexModel([("school", ASCENDING)]),
        IndexModel([("measurements.weight_lb", ASCENDING)]),
        IndexModel([("athletic.forty", ASCENDING)]),
        IndexModel([("pff_player_id", ASCENDING)], sparse=True),
        IndexModel([("name", TEXT), ("school", TEXT)], name="name_school_text"),
    ])
    db.player_seasons.create_indexes([
        IndexModel([("pff_player_id", ASCENDING), ("season", ASCENDING)]),
        IndexModel([("season", ASCENDING), ("position", ASCENDING)]),
        IndexModel([("prospect_id", ASCENDING)], sparse=True),
    ])
    db.draft_results.create_indexes([
        IndexModel([("draft_year", ASCENDING), ("round", ASCENDING)]),
        IndexModel([("prospect_id", ASCENDING)]),
        IndexModel([("school", ASCENDING)]),
    ])
    print("  indexes created")


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    start = time.time()
    db = get_db()
    db.command("ping")
    print(f"Loading into {MONGO_URI} / {MONGO_DB}")

    prospects = build_prospects()
    seasons = build_player_seasons() if paths.PFF_DIR.exists() else {}
    if seasons:
        link_prospects_to_seasons(prospects, seasons)
    else:
        print("  player_seasons: skipped (no PFF exports in data/raw/pff/)")
    draft_results = build_draft_results(prospects)

    insert(db, "prospects", list(prospects.values()), PROSPECT_SCHEMA)
    insert(db, "draft_results", draft_results)
    if seasons:
        insert(db, "player_seasons", list(seasons.values()))
    create_indexes(db)
    total = sum(db[c].count_documents({}) for c in db.list_collection_names())
    print(f"Done: {total:,} documents in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
