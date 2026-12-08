"""Query library for the NFL Draft MongoDB database.

Every function returns a QueryResult holding the rows *and* the exact filter or
pipeline that produced them, so the UI and the demo report can show the query.

 #  Query                                             Type
 1  search_prospects        name / school / position / class        search
 2  range_prospects         weight, 40-yard dash and RAS intervals  range
 3  top_ras                 highest RAS at a position and class     ranking
 4  avg_measurables         avg 40 and weight by position and class aggregation
 5  edge_pass_rush          EDGE above a pass-rush win-rate cutoff  range
 6  position_counts         prospects per position per class        aggregation
 7  top_predicted           earliest predicted rounds in a class    ranking
 8  player_profile          prospect + season history ($lookup)     search / time-based
 9  model_accuracy          predicted vs actual round ($lookup)     aggregation (join)
10  school_draft_capital    schools ranked by early-round picks     aggregation / ranking
"""
import re
from dataclasses import dataclass, field

from nfl_draft.db.connection import get_db

PROSPECT_FIELDS = {"name": 1, "school": 1, "pos_group": 1, "draft_year": 1,
                   "measurements.height_in": 1, "measurements.weight_lb": 1,
                   "athletic.forty": 1, "athletic.ras": 1,
                   "prediction.predicted_round": 1, "draft.round": 1, "draft.pick": 1}


@dataclass
class QueryResult:
    number: int
    title: str
    kind: str
    collection: str
    operation: str          # "find" or "aggregate"
    spec: dict              # filter/sort/limit for find, {"pipeline": [...]} for aggregate
    rows: list = field(default_factory=list)


def flatten(doc, prefix=""):
    """{'athletic': {'ras': 9.1}} → {'athletic.ras': 9.1} (for tables)."""
    out = {}
    for k, v in doc.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif not isinstance(v, list):
            out[key] = v
    return out


def _find(number, title, kind, collection, filt, projection=None, sort=None, limit=0):
    cursor = get_db()[collection].find(filt, projection)
    if sort:
        cursor = cursor.sort(sort)
    if limit:
        cursor = cursor.limit(limit)
    spec = {"filter": filt}
    if projection:
        spec["projection"] = projection
    if sort:
        spec["sort"] = dict(sort)
    if limit:
        spec["limit"] = limit
    return QueryResult(number, title, kind, collection, "find", spec, list(cursor))


def _aggregate(number, title, kind, collection, pipeline):
    rows = list(get_db()[collection].aggregate(pipeline))
    return QueryResult(number, title, kind, collection, "aggregate", {"pipeline": pipeline}, rows)


def _year_filter(years):
    lo, hi = years
    return {"$gte": int(lo), "$lte": int(hi)}


# 1 ─ search ───────────────────────────────────────────────────────────────────
def search_prospects(name=None, school=None, pos_group=None, draft_year=None, limit=100):
    filt = {}
    if name:
        filt["name"] = {"$regex": re.escape(name.strip()), "$options": "i"}
    if school:
        filt["school"] = {"$regex": re.escape(school.strip()), "$options": "i"}
    if pos_group:
        filt["pos_group"] = pos_group
    if draft_year:
        filt["draft_year"] = int(draft_year)
    return _find(1, "Find prospects by name, school, position or class", "search", "prospects",
                 filt, PROSPECT_FIELDS, [("draft_year", -1), ("name", 1)], limit)


# 2 ─ range ────────────────────────────────────────────────────────────────────
def range_prospects(weight=None, forty=None, ras=None, pos_group=None, years=(2010, 2026), limit=200):
    filt = {"draft_year": _year_filter(years)}
    if pos_group:
        filt["pos_group"] = pos_group
    for path, bounds in (("measurements.weight_lb", weight), ("athletic.forty", forty),
                         ("athletic.ras", ras)):
        if bounds:
            filt[path] = {"$gte": float(bounds[0]), "$lte": float(bounds[1])}
    return _find(2, "Prospects within weight / 40-yard dash / RAS intervals", "range", "prospects",
                 filt, PROSPECT_FIELDS, [("athletic.ras", -1), ("athletic.forty", 1)], limit)


# 3 ─ ranking ──────────────────────────────────────────────────────────────────
def top_ras(pos_group="WR", draft_year=2026, n=10):
    filt = {"pos_group": pos_group, "draft_year": int(draft_year), "athletic.ras": {"$exists": True}}
    return _find(3, f"Top {n} RAS: {pos_group}, {draft_year} class", "ranking", "prospects",
                 filt, PROSPECT_FIELDS, [("athletic.ras", -1)], n)


# 4 ─ aggregation ──────────────────────────────────────────────────────────────
def avg_measurables(pos_groups=None, years=(2010, 2026)):
    match = {"draft_year": _year_filter(years), "pos_group": {"$ne": "ST"}}
    if pos_groups:
        match["pos_group"] = {"$in": list(pos_groups)}
    pipeline = [
        {"$match": match},
        {"$group": {"_id": {"pos_group": "$pos_group", "draft_year": "$draft_year"},
                    "avg_forty": {"$avg": "$athletic.forty"},
                    "avg_weight": {"$avg": "$measurements.weight_lb"},
                    "timed_forty": {"$sum": {"$cond": [{"$ifNull": ["$athletic.forty", False]}, 1, 0]}},
                    "prospects": {"$sum": 1}}},
        {"$project": {"_id": 0, "pos_group": "$_id.pos_group", "draft_year": "$_id.draft_year",
                      "avg_forty": {"$round": ["$avg_forty", 3]},
                      "avg_weight": {"$round": ["$avg_weight", 1]},
                      "timed_forty": 1, "prospects": 1}},
        {"$sort": {"pos_group": 1, "draft_year": 1}},
    ]
    return _aggregate(4, "Average 40-yard dash and weight by position and class", "aggregation",
                      "prospects", pipeline)


# 5 ─ range on a position-specific field ───────────────────────────────────────
def edge_pass_rush(min_win_rate=15.0, years=(2015, 2026), min_snaps=150, limit=50):
    filt = {"pos_group": "EDGE", "draft_year": _year_filter(years),
            "production.pass_rush_win_rate": {"$gte": float(min_win_rate)},
            "production.snap_counts_pass_rush": {"$gte": int(min_snaps)}}
    projection = {**PROSPECT_FIELDS, "production.pass_rush_win_rate": 1,
                  "production.true_pass_set_pass_rush_win_rate": 1,
                  "production.snap_counts_pass_rush": 1}
    return _find(5, f"EDGE prospects with pass-rush win rate ≥ {min_win_rate}% (min {min_snaps} rush snaps)", "range", "prospects",
                 filt, projection, [("production.pass_rush_win_rate", -1)], limit)


# 6 ─ aggregation ──────────────────────────────────────────────────────────────
def position_counts(years=(2010, 2026)):
    pipeline = [
        {"$match": {"draft_year": _year_filter(years)}},
        {"$group": {"_id": {"draft_year": "$draft_year", "pos_group": "$pos_group"},
                    "prospects": {"$sum": 1},
                    "drafted": {"$sum": {"$cond": ["$draft.drafted", 1, 0]}}}},
        {"$project": {"_id": 0, "draft_year": "$_id.draft_year", "pos_group": "$_id.pos_group",
                      "prospects": 1, "drafted": 1}},
        {"$sort": {"draft_year": 1, "pos_group": 1}},
    ]
    return _aggregate(6, "Prospect counts by position across draft classes", "aggregation",
                      "prospects", pipeline)


# 7 ─ ranking ──────────────────────────────────────────────────────────────────
def top_predicted(draft_year=2026, n=20, pos_group=None):
    filt = {"draft_year": int(draft_year), "prediction.predicted_round": {"$exists": True}}
    if pos_group:
        filt["pos_group"] = pos_group
    projection = {**PROSPECT_FIELDS, "prediction.board_rank": 1}
    return _find(7, f"Top {n} earliest predicted rounds, {draft_year} class", "ranking", "prospects",
                 filt, projection, [("prediction.predicted_round", 1), ("prediction.board_rank", 1)], n)


# 8 ─ search + time-based ($lookup) ────────────────────────────────────────────
def player_profile(prospect_id):
    pipeline = [
        {"$match": {"_id": prospect_id}},
        {"$lookup": {"from": "player_seasons", "localField": "pff_player_id",
                     "foreignField": "pff_player_id", "as": "seasons",
                     "pipeline": [{"$sort": {"season": 1}},
                                  {"$project": {"_id": 0, "season": 1, "team": 1, "position": 1,
                                                "games": 1, "stats": 1}}]}},
    ]
    return _aggregate(8, "Player profile with season-by-season PFF history", "search / time-based",
                      "prospects", pipeline)


def name_options(text, limit=15):
    """Type-ahead helper for the profile picker (anchored, case-insensitive)."""
    filt = {"name": {"$regex": "^" + re.escape(text.strip()), "$options": "i"}} if text else {}
    rows = get_db().prospects.find(filt, {"name": 1, "draft_year": 1, "pos_group": 1, "school": 1}) \
        .sort([("draft_year", -1), ("name", 1)]).limit(limit)
    return [{"label": f"{r['name']} · {r['pos_group']} · {r['school']} · {r['draft_year']}",
             "value": r["_id"]} for r in rows]


# 9 ─ aggregation with a join ──────────────────────────────────────────────────
def model_accuracy(years=(2024, 2025)):
    pipeline = [
        {"$match": {"draft_year": _year_filter(years), "round": {"$lte": 7}}},
        {"$lookup": {"from": "prospects", "localField": "prospect_id", "foreignField": "_id",
                     "as": "prospect"}},
        {"$unwind": "$prospect"},
        {"$match": {"prospect.prediction.predicted_round": {"$exists": True}}},
        {"$project": {"pos_group": "$prospect.pos_group", "round": 1,
                      "predicted": "$prospect.prediction.predicted_round",
                      "error": {"$abs": {"$subtract": ["$prospect.prediction.predicted_round", "$round"]}}}},
        {"$group": {"_id": "$pos_group", "players": {"$sum": 1},
                    "mae": {"$avg": "$error"},
                    "within_one": {"$avg": {"$cond": [{"$lte": ["$error", 1]}, 1, 0]}},
                    "avg_predicted": {"$avg": "$predicted"}, "avg_actual": {"$avg": "$round"}}},
        {"$project": {"_id": 0, "pos_group": "$_id", "players": 1, "mae": {"$round": ["$mae", 2]},
                      "within_one_pct": {"$round": [{"$multiply": ["$within_one", 100]}, 1]},
                      "avg_predicted": {"$round": ["$avg_predicted", 2]},
                      "avg_actual": {"$round": ["$avg_actual", 2]}}},
        {"$sort": {"mae": 1}},
    ]
    return _aggregate(9, "Model accuracy: predicted vs actual round by position", "aggregation (join)",
                      "draft_results", pipeline)


def prediction_pairs(years=(2024, 2025)):
    """Per-player predicted vs actual rounds (for the accuracy scatter)."""
    pipeline = [
        {"$match": {"draft_year": _year_filter(years), "prediction.predicted_round": {"$exists": True},
                    "draft.drafted": True}},
        {"$project": {"_id": 0, "name": 1, "pos_group": 1, "draft_year": 1,
                      "predicted": "$prediction.predicted_round", "actual": "$draft.round"}},
    ]
    return list(get_db().prospects.aggregate(pipeline))


# 10 ─ aggregation + ranking ───────────────────────────────────────────────────
def school_draft_capital(years=(2015, 2025), max_round=1, n=15):
    pipeline = [
        {"$match": {"draft_year": _year_filter(years), "round": {"$lte": int(max_round)}}},
        {"$group": {"_id": "$school", "picks": {"$sum": 1},
                    "positions": {"$addToSet": "$pos_group"}, "best_pick": {"$min": "$pick"}}},
        {"$sort": {"picks": -1, "best_pick": 1}},
        {"$limit": n},
        {"$project": {"_id": 0, "school": "$_id", "picks": 1, "best_pick": 1,
                      "position_groups": {"$size": "$positions"}}},
    ]
    label = "1st-round" if max_round == 1 else f"round 1–{max_round}"
    return _aggregate(10, f"Schools ranked by {label} picks, {years[0]}–{years[1]}",
                      "aggregation / ranking", "draft_results", pipeline)


def db_stats():
    db = get_db()
    return {name: db[name].estimated_document_count() for name in
            ("prospects", "player_seasons", "draft_results")}
