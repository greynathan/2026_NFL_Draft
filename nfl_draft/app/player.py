"""Player page: measurables up top, then athletic percentiles, production, college career and comps.

Percentiles place a prospect among every prospect at his position in the database (all classes).
"""
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import ALL, Input, Output, callback, dcc, html

from nfl_draft.app import theme as t
from nfl_draft.db import queries as q

# (path, label, formatter, unit, direction): direction -1 = lower is better
MEASURABLES = [
    ("measurements.height_in", "Height", t.height_ft, "", 1),
    ("measurements.weight_lb", "Weight", t.num("{:.0f}"), "lb", 1),
    ("measurements.arm_in", "Arm", t.inches_frac, "", 1),
    ("athletic.forty", "40 yd", t.num("{:.2f}"), "s", -1),
    ("athletic.vertical", "Vertical", t.num("{:.1f}"), "in", 1),
    ("athletic.broad_jump", "Broad", t.feet_inches, "", 1),
    ("athletic.three_cone", "3-Cone", t.num("{:.2f}"), "s", -1),
    ("athletic.shuttle", "Shuttle", t.num("{:.2f}"), "s", -1),
    ("athletic.bench", "Bench", t.num("{:.0f}"), "reps", 1),
]

_RUSH = [("pass_rush_win_rate", "Pass-rush win %", "{:.1f}", 1),
         ("true_pass_set_pass_rush_win_rate", "True-set win %", "{:.1f}", 1),
         ("snap_counts_pass_rush", "Pass-rush snaps", "{:,.0f}", 0), ("stop_percent", "Run stop %", "{:.1f}", 1)]
_COVER = [("yards_per_coverage_snap", "Yds / cov snap", "{:.2f}", -1),
          ("coverage_snaps_per_target", "Cov snaps / tgt", "{:.1f}", 1),
          ("forced_incompletion_rate", "Forced inc %", "{:.1f}", 1), ("qb_rating_against", "QB rtg against", "{:.1f}", -1),
          ("catch_rate", "Catch % allowed", "{:.1f}", -1), ("interceptions", "INT", "{:.0f}", 1),
          ("pass_break_ups", "PBU", "{:.0f}", 1), ("missed_tackle_rate", "Missed tkl %", "{:.1f}", -1)]
_CATCH = [("yprr", "Yds / route run", "{:.2f}", 1), ("receptions", "Receptions", "{:.0f}", 1),
          ("yards_per_reception", "Yds / rec", "{:.1f}", 1), ("avg_depth_of_target", "aDOT", "{:.1f}", 0),
          ("contested_catch_rate", "Contested catch %", "{:.1f}", 1), ("drop_rate", "Drop %", "{:.1f}", -1),
          ("yards_after_catch_per_reception", "YAC / rec", "{:.1f}", 1), ("slot_rate", "Slot %", "{:.1f}", 0)]
_BLOCK = [("true_pass_set_pressure_rate", "True-set pressure %", "{:.1f}", -1),
          ("true_pass_set_sack_rate", "True-set sack %", "{:.2f}", -1),
          ("grades_run_block", "Run-block grade", "{:.1f}", 1), ("penalty_rate", "Penalty %", "{:.2f}", -1),
          ("snap_counts_pass_block", "Pass-block snaps", "{:,.0f}", 0),
          ("snap_counts_run_block", "Run-block snaps", "{:,.0f}", 0), ("gap_rate", "Gap scheme %", "{:.1f}", 0),
          ("zone_rate", "Zone scheme %", "{:.1f}", 0)]
# Final college season, from the model dataset: (field, label, format, direction; 0 = no tier)
PRODUCTION = {
    "QB": [("qb_rating", "QB rating", "{:.1f}", 1), ("ypa", "Yds / att", "{:.1f}", 1), ("epa", "EPA / play", "{:.2f}", 1),
           ("btt_rate", "Big-time throw %", "{:.1f}", 1), ("twp_rate", "Turnover-worthy %", "{:.1f}", -1),
           ("avg_depth_of_target", "aDOT", "{:.1f}", 0), ("sack_percent", "Sack %", "{:.1f}", -1),
           ("pressure_to_sack_rate", "Pressure → sack %", "{:.1f}", -1)],
    "RB": [("yards", "Rush yards", "{:,.0f}", 1), ("ypa", "Yds / carry", "{:.1f}", 1),
           ("yco_attempt", "Yds after contact / att", "{:.2f}", 1), ("mtf_per_attempt", "Missed tkl forced / att", "{:.2f}", 1),
           ("elusive_rating", "Elusive rating", "{:.1f}", 1), ("breakaway_percent", "Breakaway %", "{:.1f}", 1),
           ("explosive_rate", "Explosive %", "{:.1f}", 1), ("yprr", "Yds / route run", "{:.2f}", 1)],
    "WR": _CATCH, "TE": _CATCH[:7] + [("grades_run_block", "Run-block grade", "{:.1f}", 1)],
    "OT": _BLOCK, "IOL": _BLOCK, "EDGE": _RUSH, "DT": _RUSH,
    "LB": [("stop_percent", "Run stop %", "{:.1f}", 1), ("missed_tackle_rate", "Missed tkl %", "{:.1f}", -1),
           ("avg_depth_of_tackle", "Depth of tackle", "{:.1f}", -1), ("pass_rush_win_rate", "Pass-rush win %", "{:.1f}", 1),
           ("yards_per_coverage_snap", "Yds / cov snap", "{:.2f}", -1),
           ("forced_incompletion_rate", "Forced inc %", "{:.1f}", 1), ("interceptions", "INT", "{:.0f}", 1),
           ("pass_break_ups", "PBU", "{:.0f}", 1)],
    "CB": _COVER, "S": _COVER,
}

# PFF season table: (category, field, header, format)
_COV_COLS = [("coverage", "snap_counts_coverage", "Cov snaps", "{:,.0f}"), ("coverage", "targets", "Tgt", "{:.0f}"),
             ("coverage", "receptions", "Rec", "{:.0f}"), ("coverage", "yards", "Yds", "{:,.0f}"),
             ("coverage", "interceptions", "INT", "{:.0f}"), ("coverage", "pass_break_ups", "PBU", "{:.0f}"),
             ("coverage", "qb_rating_against", "Rtg agst", "{:.1f}"),
             ("coverage", "grades_coverage_defense", "Cov grade", "{:.1f}")]
_DL_COLS = [("pass_rush", "snap_counts_pass_rush", "Rush snaps", "{:,.0f}"),
            ("pass_rush", "total_pressures", "Pressures", "{:.0f}"), ("pass_rush", "sacks", "Sacks", "{:.0f}"),
            ("pass_rush", "pass_rush_win_rate", "Win %", "{:.1f}"), ("run_defense", "stops", "Stops", "{:.0f}"),
            ("pass_rush", "grades_pass_rush_defense", "Rush grade", "{:.1f}"),
            ("run_defense", "grades_run_defense", "Run-D grade", "{:.1f}")]
_OL_COLS = [("pass_blocking", "snap_counts_pass_block", "PB snaps", "{:,.0f}"),
            ("pass_blocking", "pressures_allowed", "Press. allowed", "{:.0f}"),
            ("pass_blocking", "sacks_allowed", "Sacks allowed", "{:.0f}"), ("pass_blocking", "pbe", "PBE", "{:.1f}"),
            ("pass_blocking", "grades_pass_block", "PB grade", "{:.1f}"),
            ("run_blocking", "grades_run_block", "RB grade", "{:.1f}")]
_REC_COLS = [("receiving", "targets", "Tgt", "{:.0f}"), ("receiving", "receptions", "Rec", "{:.0f}"),
             ("receiving", "yards", "Yds", "{:,.0f}"), ("receiving", "touchdowns", "TD", "{:.0f}"),
             ("receiving", "yprr", "YPRR", "{:.2f}"), ("receiving", "drop_rate", "Drop %", "{:.1f}"),
             ("receiving", "grades_pass_route", "Route grade", "{:.1f}")]
CAREER = {
    "QB": [("passing", "attempts", "Att", "{:,.0f}"), ("passing", "completion_percent", "Cmp %", "{:.1f}"),
           ("passing", "yards", "Yds", "{:,.0f}"), ("passing", "touchdowns", "TD", "{:.0f}"),
           ("passing", "interceptions", "INT", "{:.0f}"), ("passing", "ypa", "Y/A", "{:.1f}"),
           ("passing", "btt_rate", "BTT %", "{:.1f}"), ("passing", "twp_rate", "TWP %", "{:.1f}"),
           ("passing", "grades_pass", "Pass grade", "{:.1f}")],
    "RB": [("rushing", "attempts", "Att", "{:.0f}"), ("rushing", "yards", "Yds", "{:,.0f}"),
           ("rushing", "touchdowns", "TD", "{:.0f}"), ("rushing", "ypa", "Y/A", "{:.1f}"),
           ("rushing", "yco_attempt", "YCO/A", "{:.2f}"), ("rushing", "elusive_rating", "Elusive", "{:.1f}"),
           ("receiving", "receptions", "Rec", "{:.0f}"), ("receiving", "yards", "Rec yds", "{:,.0f}"),
           ("rushing", "grades_run", "Run grade", "{:.1f}")],
    "WR": _REC_COLS, "TE": _REC_COLS + [("run_blocking", "grades_run_block", "RB grade", "{:.1f}")],
    "OT": _OL_COLS, "IOL": _OL_COLS, "EDGE": _DL_COLS, "DT": _DL_COLS,
    "LB": [("run_defense", "tackles", "Tkl", "{:.0f}"), ("run_defense", "stops", "Stops", "{:.0f}"),
           ("run_defense", "missed_tackle_rate", "Missed %", "{:.1f}"), ("pass_rush", "sacks", "Sacks", "{:.0f}"),
           ("coverage", "targets", "Tgt", "{:.0f}"), ("coverage", "yards_per_coverage_snap", "Yds/cov", "{:.2f}"),
           ("run_defense", "grades_run_defense", "Run-D grade", "{:.1f}"),
           ("coverage", "grades_coverage_defense", "Cov grade", "{:.1f}")],
    "CB": _COV_COLS, "S": _COV_COLS,
}
# PFF grades drawn on the career chart
GRADES = {
    "QB": [("passing", "grades_pass", "Passing")], "RB": [("rushing", "grades_run", "Rushing")],
    "WR": [("receiving", "grades_pass_route", "Route running")],
    "TE": [("receiving", "grades_pass_route", "Route running"), ("run_blocking", "grades_run_block", "Run blocking")],
    "OT": [("pass_blocking", "grades_pass_block", "Pass blocking"), ("run_blocking", "grades_run_block", "Run blocking")],
    "IOL": [("pass_blocking", "grades_pass_block", "Pass blocking"), ("run_blocking", "grades_run_block", "Run blocking")],
    "EDGE": [("pass_rush", "grades_pass_rush_defense", "Pass rush"), ("run_defense", "grades_run_defense", "Run defense")],
    "DT": [("pass_rush", "grades_pass_rush_defense", "Pass rush"), ("run_defense", "grades_run_defense", "Run defense")],
    "LB": [("run_defense", "grades_run_defense", "Run defense"), ("coverage", "grades_coverage_defense", "Coverage")],
    "CB": [("coverage", "grades_coverage_defense", "Coverage")], "S": [("coverage", "grades_coverage_defense", "Coverage")],
}
COMP_FIELDS = [m[0] for m in MEASURABLES]
LAST_DRAFT = 2025


def get(doc, path):
    for k in path.split("."):
        if not isinstance(doc, dict):
            return None
        doc = doc.get(k)
    return doc


def rank(ranks, path, direction):
    """(percentile where higher is better, pool size) from a percentile_ranks result."""
    r = ranks.get(path) or {}
    n, pct = r.get("n", 0), r.get("pct")
    if pct is None or n < 20:
        return float("nan"), n
    return (pct if direction > 0 else 100 - pct), n


ATHLETIC = [*MEASURABLES, ("athletic.ras", "RAS", t.num("{:.2f}"), "", 1)]


# ── Hero ─────────────────────────────────────────────────────────────────────
def _measurables(p, ranks):
    cells = []
    for path, label, fmt, unit, direction in MEASURABLES:
        v = get(p, path)
        if t.missing(v):
            cells.append(html.Div([html.Div(label, className="meas-label"),
                                   html.Div("—", className="meas-val empty")], className="meas-cell"))
            continue
        pct, n = rank(ranks, path, direction)
        tip = (f"{t.ordinal(pct)} percentile among {n:,} {p['pos_group']} prospects"
               + (" (lower is better)" if direction < 0 else "")) if n else None
        cells.append(html.Div([html.Div(label, className="meas-label"),
                               html.Div([fmt(v), html.Span(unit, className="meas-unit") if unit else None],
                                        className="meas-val"),
                               t.tier_tag(pct, tip)], className="meas-cell"))
    return html.Div(cells, className="measurables")


def _value_boxes(p, ranks):
    pred, draft = p.get("prediction", {}), p.get("draft", {})
    ras = get(p, "athletic.ras")

    def box(label, value, sub, cls="", extra=None):
        return html.Div([html.Div(label, className="stat-label"), html.Div(value, className="value-amt"),
                         html.Div(sub, className="value-sub"), extra], className=f"value-box {cls}")

    proj = pred.get("predicted_round")
    boxes = [box("Projected round", f"{proj:.1f}" if proj is not None else "—",
                 f"Ridge model · board #{pred['board_rank']}" if pred.get("board_rank") else
                 "No model projection for this class", "next")]

    if p["draft_year"] > LAST_DRAFT:
        boxes.append(box("Draft result", "Pending", f"{p['draft_year']} class"))
    elif draft.get("drafted"):
        tag, status = None, ""
        if proj is not None:
            diff = draft["round"] - proj
            status = "above" if diff <= -0.75 else "below" if diff >= 0.75 else "at"
            text = {"above": f"Went {abs(diff):.1f} rd earlier", "below": f"Went {diff:.1f} rd later",
                    "at": "On projection"}[status]
            tag = html.Span(text, className=f"value-tag {status}")
        boxes.append(box("Draft result", f"Rd {draft['round']}", f"Pick {draft['pick']} overall",
                         f"actual {status}", tag))
    elif "drafted" in draft:
        boxes.append(box("Draft result", "UDFA", "Went undrafted",
                         "actual below" if proj is not None and proj < 6.5 else ""))
    else:
        boxes.append(box("Draft result", "—", "No draft record"))

    if t.missing(ras):
        boxes.append(box("RAS", "—", "Relative Athletic Score"))
    else:
        pct, n = rank(ranks, "athletic.ras", 1)
        boxes.append(box("RAS", f"{ras:.2f}", "Relative Athletic Score / 10", "",
                         t.tier_tag(pct, f"{t.ordinal(pct)} percentile among {n:,} {p['pos_group']}s")))
    return html.Div(boxes, className="value-boxes")


def _hero(p, ranks, n_seasons):
    pred = p.get("prediction", {})
    chips = [t.chip(p["pos_group"])]
    if pred.get("board_rank"):
        chips.append(t.chip(f"#{pred['board_rank']}", " on board", gold=True))
    games = get(p, "production.player_game_count")
    if n_seasons:
        chips.append(t.chip(n_seasons, " PFF seasons"))
    elif games:
        chips.append(t.chip(f"{games:.0f}", " games"))
    if get(p, "data_issues"):
        chips.append(html.Span("Data flag", className="chip chip-warn",
                               title="Removed at load as out of range: " + "; ".join(p["data_issues"])))
    return html.Div([
        html.Div([
            html.Div([html.H1(p["name"], className="player-name"),
                      html.Div(f"{p.get('school') or '—'}  ·  {p['pos_group']}  ·  {p['draft_year']} class",
                               className="player-team"),
                      html.Div(chips, className="chips hero-sub")], className="hero-id"),
            _value_boxes(p, ranks),
        ], className="hero-top"),
        _measurables(p, ranks),
    ], className="surface player-hero")


# ── Body ─────────────────────────────────────────────────────────────────────
def _percentile_fig(p, ranks):
    labels, pcts, texts, colors = [], [], [], []
    for path, label, fmt, unit, direction in ATHLETIC:
        v = get(p, path)
        pct, n = rank(ranks, path, direction)
        if t.missing(v) or t.missing(pct):
            continue
        labels.append(f"{label}  {fmt(v)}")
        pcts.append(round(pct))
        texts.append(f"{label}: {fmt(v)}{(' ' + unit) if unit else ''}<br>{t.ordinal(pct)} percentile of {n:,}")
        colors.append(t.tier(pct)[1])
    if not pcts:
        return None
    fig = go.Figure(go.Bar(x=pcts, y=labels, orientation="h", marker=dict(color=colors, cornerradius=4),
                           text=pcts, textposition="outside", textfont=dict(color=t.TEXT, size=12),
                           constraintext="none", hovertext=texts, hoverinfo="text", cliponaxis=False))
    fig.add_vline(x=50, line=dict(color=t.LINE_STRONG, width=1, dash="dot"))
    t.style_fig(fig, 40 * len(pcts) + 40, dict(l=128, r=30, t=6, b=30))
    fig.update_xaxes(range=[0, 100], tickvals=[0, 10, 30, 50, 70, 90, 100], showgrid=True)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ", tickmode="array", tickvals=labels)
    fig.update_layout(bargap=0.3, uniformtext=dict(minsize=11, mode="show"))
    return fig


def _production(p, ranks):
    tiles = []
    for field, label, fmt, direction in PRODUCTION.get(p["pos_group"], []):
        v = get(p, f"production.{field}")
        if t.missing(v):
            continue
        tag = None
        if direction:
            pct, n = rank(ranks, f"production.{field}", direction)
            tag = t.tier_tag(pct, f"{t.ordinal(pct)} percentile among {n:,} {p['pos_group']} prospects"
                             if n else None)
        tiles.append(html.Div([html.Div(label, className="stat-label"),
                               html.Div(fmt.format(v), className="metric-value"), tag], className="metric"))
    if not tiles:
        return html.P("No final-season production on file for this prospect.", className="note")
    return html.Div(tiles, className="metric-grid")


def _grade_fig(p, seasons):
    fig = go.Figure()
    for (cat, field, label), color in zip(GRADES.get(p["pos_group"], []), [t.NAVY, t.RED]):
        pts = [(s["season"], get(s, f"stats.{cat}.{field}")) for s in seasons]
        pts = [(x, y) for x, y in pts if y is not None]
        if pts:
            fig.add_trace(go.Scatter(x=[x for x, _ in pts], y=[y for _, y in pts], name=label, mode="lines+markers",
                                     line=dict(color=color, width=2), marker=dict(size=9, color=color),
                                     hovertemplate=f"{label} %{{x}}: %{{y:.1f}}<extra></extra>"))
    if not fig.data:
        return None
    t.style_fig(fig, 260)
    fig.update_xaxes(dtick=1, showgrid=False)
    fig.update_yaxes(range=[30, 100], title="PFF grade")
    fig.update_layout(legend=dict(orientation="h", y=1.1, x=0), hovermode="x unified")
    return fig


def _career_table(p, seasons):
    cols = CAREER.get(p["pos_group"], [])
    head = html.Tr([html.Th("Season"), html.Th("Team"), html.Th("G")] + [html.Th(c[2]) for c in cols])
    body = []
    for s in seasons:
        cells = [html.Td(s["season"]), html.Td(s.get("school") or s.get("team")), html.Td(s.get("games") or "—")]
        for cat, field, _, fmt in cols:
            v = get(s, f"stats.{cat}.{field}")
            cells.append(html.Td("—" if v is None else fmt.format(v)))
        body.append(html.Tr(cells, className="current" if s["season"] == p["draft_year"] - 1 else None))
    return html.Div(html.Table([html.Thead(head), html.Tbody(body)], className="stat-table"), className="table-wrap")


COMP_SHOW = ["measurements.height_in", "measurements.weight_lb", "athletic.forty", "athletic.vertical",
             "athletic.broad_jump", "athletic.three_cone"]


def _comps_table(p, comps):
    def fmt(path, doc):
        v = get(doc, path)
        return next(m[2] for m in MEASURABLES if m[0] == path)(v) or "—"

    def outcome(d):
        draft = d.get("draft", {})
        if draft.get("drafted") is True:
            return f"Rd {draft['round']} · #{draft['pick']}"
        return "UDFA" if draft.get("drafted") is False else "—"

    head = html.Tr([html.Th("Player"), html.Th("Class"), html.Th("School")] +
                   [html.Th(next(m[1] for m in MEASURABLES if m[0] == c)) for c in COMP_SHOW] +
                   [html.Th("Distance"), html.Th("Drafted")])
    me_row = html.Tr([html.Td(p["name"]), html.Td(p["draft_year"]), html.Td(p.get("school"))] +
                     [html.Td(fmt(c, p)) for c in COMP_SHOW] + [html.Td("—"), html.Td("—")], className="current")
    rows = [html.Tr([html.Td(dcc.Link(d["name"], href=f"/player/{d['_id']}")), html.Td(d["draft_year"]),
                     html.Td(d.get("school"))] + [html.Td(fmt(c, d)) for c in COMP_SHOW] +
                    [html.Td(f"{d['distance']:.2f}"), html.Td(outcome(d))]) for d in comps]
    return html.Div(html.Table([html.Thead(head), html.Tbody([me_row, *rows])], className="stat-table comps"),
                    className="table-wrap")


def layout(pid):
    doc = q.prospect_doc(pid)
    if not doc.rows:
        return html.Div([html.Div("Player not found.", className="surface empty-state"),
                         dcc.Link("← Back to the board", href="/", className="back-link")])
    p = doc.rows[0]
    pos = p["pos_group"]

    # One MongoDB query per visualization; each card shows the query behind it.
    ath_values = {path: get(p, path) for path, *_ in ATHLETIC if not t.missing(get(p, path))}
    ath = q.percentile_ranks(pos, ath_values) if ath_values else None
    ath_ranks = ath.rows if ath else {}

    prod_values = {f"production.{f}": get(p, f"production.{f}") for f, _, _, d in PRODUCTION.get(pos, [])
                   if d and not t.missing(get(p, f"production.{f}"))}
    prod = q.percentile_ranks(pos, prod_values) if prod_values else None

    grade_fields = [f"stats.{c}.{f}" for c, f, _ in GRADES.get(pos, [])]
    grades = q.grade_history(p["pff_player_id"], grade_fields) if p.get("pff_player_id") else None
    career = q.player_profile(pid) if p.get("pff_player_id") else None
    seasons = career.rows[0].get("seasons", []) if career and career.rows else []

    comp_values = {c: get(p, c) for c in COMP_FIELDS if not t.missing(get(p, c))}
    comp_stats, comps = (q.athletic_comps(pid, pos, comp_values, LAST_DRAFT)
                         if len(comp_values) >= 4 else (None, None))

    pfig = _percentile_fig(p, ath_ranks)
    gfig = _grade_fig(p, grades.rows) if grades else None
    pool_n = max((r.get("n", 0) for r in ath_ranks.values()), default=0)

    n_views = iter(range(100))

    def qv(*results, caption=None):
        results = [r for r in results if r is not None]
        return t.query_view(results, caption, {"type": "qv", "index": next(n_views)}) if results else None

    return html.Div([
        html.Div([dcc.Link("← Big Board", href="/", className="back-link"),
                  dbc.Switch(id="show-queries", label="Show MongoDB queries", value=False,
                             className="query-switch", persistence=True, persistence_type="session")],
                 className="player-toolbar"),
        _hero(p, ath_ranks, len(seasons)),
        html.Div(qv(doc, caption="Header: the prospect document (tiers come from the percentile query below)"),
                 className="hero-query"),
        dbc.Row([
            dbc.Col(html.Div([t.card_head("Athletic percentiles", f"vs {pos} prospects, 2010–2026"
                                          + (f" (up to {pool_n:,} per test)" if pool_n else "")),
                              dcc.Graph(figure=pfig, config=t.GRAPH_CONFIG,
                                        style={"height": f"{pfig.layout.height}px"}) if pfig else
                              html.P("No combine testing on file.", className="note"),
                              qv(ath, caption="One $group pass counts prospects below / equal to each value")],
                             className="surface chart-card"), lg=5),
            dbc.Col(html.Div([t.card_head("Final college season", "production · tier vs position"),
                              _production(p, prod.rows if prod else {}),
                              qv(prod, caption="Same $group percentile pattern on the nested production fields")],
                             className="surface chart-card"), lg=7),
        ], className="g-3 mt-1"),
        t.section("College career", "PFF season grades and stats" if seasons else None),
        (html.Div([
            html.Div([t.card_head("PFF grades by season"),
                      dcc.Graph(figure=gfig, config=t.GRAPH_CONFIG, style={"height": "260px"}),
                      qv(grades, caption="find on player_seasons, projecting only the grade fields, sorted by season")],
                     className="surface chart-card") if gfig else None,
            html.Div([_career_table(p, seasons),
                      qv(career, caption="$lookup joins the prospect to every linked PFF season")],
                     className="surface chart-card mt-3"),
        ]) if seasons else html.Div("No PFF season history linked to this prospect.", className="surface empty-state")),
        t.section("Athletic comps", "closest measurables at the position, classes through 2025"),
        html.Div([_comps_table(p, comps.rows) if comps and comps.rows else
                  html.P("Not enough testing on file to find comparisons.", className="note"),
                  qv(comp_stats, comps, caption="Step 1 $group: mean and SD per test · Step 2: z-score distance, "
                                                 "computed and sorted in MongoDB")],
                 className="surface chart-card"),
    ])


@callback(Output({"type": "qv", "index": ALL}, "open"), Input("show-queries", "value"),
          Input({"type": "qv", "index": ALL}, "id"))
def toggle_queries(show, ids):
    """Open or close every query panel on the page at once (for presenting)."""
    return [bool(show)] * len(ids)
