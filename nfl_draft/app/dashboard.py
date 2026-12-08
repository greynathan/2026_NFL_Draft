"""Dash web UI for the NFL Draft MongoDB database.

    python -m nfl_draft.app          → http://localhost:8050

Every panel calls a function in nfl_draft.db.queries and shows the exact MongoDB
query it ran under "View MongoDB query".
"""
import json

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

from nfl_draft.db import queries as q
from nfl_draft.db.connection import get_db
from nfl_draft.db.normalize import POS_GROUPS

# ── style ────────────────────────────────────────────────────────────────────
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"           # categorical slots 1–3
SERIES = [BLUE, ORANGE, AQUA, "#f2a600"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = [[0, "#f4f8fd"], [0.25, "#b6d5f8"], [0.5, "#6aabf1"], [0.75, "#2370cd"], [1, "#0e3d7e"]]
FIELD_POS = [p for p in POS_GROUPS if p != "ST"]
YEARS = list(range(2010, 2027))

LABELS = {"name": "Player", "school": "School", "pos_group": "Pos", "draft_year": "Class",
          "measurements.height_in": "Ht", "measurements.weight_lb": "Wt",
          "athletic.forty": "40 yd", "athletic.ras": "RAS",
          "prediction.predicted_round": "Pred. round", "prediction.board_rank": "Board rank",
          "draft.round": "Round", "draft.pick": "Pick",
          "production.pass_rush_win_rate": "PRWR %",
          "production.true_pass_set_pass_rush_win_rate": "True-set PRWR %",
          "production.snap_counts_pass_rush": "Rush snaps"}

PRIMARY_GRADES = {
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


def feet(inches):
    if inches is None:
        return None
    ft, rem = divmod(float(inches), 12)
    return f"{int(ft)}'{rem:.1f}\"".replace(".0\"", "\"")


def style_fig(fig, height=360, ytitle=None, xtitle=None):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=50, r=20, t=30, b=40),
                      font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=13, color=TEXT),
                      hoverlabel=dict(bgcolor="white"), legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(title=xtitle, gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(title=ytitle, gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig


def query_view(result):
    """Collapsible view of the MongoDB query behind a panel."""
    if result.operation == "aggregate":
        code = f"db.{result.collection}.aggregate({json.dumps(result.spec['pipeline'], indent=2, default=str)})"
    else:
        s = result.spec
        code = f"db.{result.collection}.find({json.dumps(s['filter'], indent=2, default=str)})"
        if "sort" in s:
            code += f"\n  .sort({json.dumps(s['sort'])})"
        if "limit" in s:
            code += f"\n  .limit({s['limit']})"
    return html.Details([
        html.Summary(f"View MongoDB query · Q{result.number} · {result.kind} · {len(result.rows)} rows",
                     className="query-summary"),
        dcc.Markdown(f"```javascript\n{code}\n```", className="query-code"),
    ], className="mt-2")


def table(table_id, rows, columns, page_size=15):
    data = []
    for r in rows:
        flat = q.flatten(r)
        if "measurements.height_in" in flat:
            flat["measurements.height_in"] = feet(flat["measurements.height_in"])
        flat["id"] = r.get("_id")
        data.append(flat)
    cols = [{"name": LABELS.get(c, c), "id": c,
             **({"type": "numeric", "format": {"specifier": ".2f"}}
                if c in ("athletic.ras", "prediction.predicted_round", "athletic.forty") else {})}
            for c in columns]
    return dash_table.DataTable(
        id=table_id, data=data, columns=cols, page_size=page_size, sort_action="native",
        style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "system-ui, sans-serif", "fontSize": 13, "padding": "6px 10px",
                    "textAlign": "left", "border": "none", "borderBottom": f"1px solid {GRID}"},
        style_header={"fontWeight": 600, "backgroundColor": "#f7f7f7", "color": TEXT},
        style_data_conditional=[{"if": {"state": "active"}, "backgroundColor": "#e8f1fc",
                                 "border": "none"}],
        tooltip_delay=0,
    )


PROSPECT_COLS = ["name", "pos_group", "school", "draft_year", "measurements.height_in",
                 "measurements.weight_lb", "athletic.forty", "athletic.ras",
                 "prediction.predicted_round", "draft.round", "draft.pick"]


def card(title, body, subtitle=None):
    return dbc.Card(dbc.CardBody([html.H5(title, className="card-title mb-1"),
                                  html.P(subtitle, className="text-muted small mb-3") if subtitle else None,
                                  *body]), className="mb-4 shadow-sm")


def dropdown(id_, options, value, **kw):
    return dcc.Dropdown(id=id_, options=options, value=value, **kw)


pos_opts = [{"label": p, "value": p} for p in FIELD_POS]
year_opts = [{"label": str(y), "value": y} for y in reversed(YEARS)]
hint = html.P("Click any player to open their profile.", className="text-muted small mb-2")

# ── layout ───────────────────────────────────────────────────────────────────
search_tab = card("Search prospects", [
    dbc.Row([
        dbc.Col(dbc.Input(id="s-name", placeholder="Player name, e.g. Nabers", debounce=True), md=3),
        dbc.Col(dbc.Input(id="s-school", placeholder="School, e.g. Ohio State", debounce=True), md=3),
        dbc.Col(dropdown("s-pos", pos_opts, None, placeholder="Any position"), md=3),
        dbc.Col(dropdown("s-year", year_opts, None, placeholder="Any class"), md=3),
    ], className="g-2 mb-3"),
    hint, html.Div(id="s-out")], "Q1 · search by name, school, position or draft class")

range_tab = card("Filter by measurables", [
    dbc.Row([
        dbc.Col([html.Label("Position", className="small"), dropdown("r-pos", pos_opts, "EDGE", placeholder="Any")], md=3),
        dbc.Col([html.Label("Draft classes", className="small"),
                 dcc.RangeSlider(id="r-years", min=2010, max=2026, step=1, value=[2015, 2026],
                                 marks={y: str(y) for y in range(2010, 2027, 4)})], md=9),
    ], className="mb-3"),
    dbc.Row([
        dbc.Col([html.Label("Weight (lb)", className="small"),
                 dcc.RangeSlider(id="r-weight", min=150, max=380, step=5, value=[240, 275],
                                 marks={w: str(w) for w in range(150, 381, 50)},
                                 tooltip={"placement": "bottom"})], md=4),
        dbc.Col([html.Label("40-yard dash (s)", className="small"),
                 dcc.RangeSlider(id="r-forty", min=4.2, max=5.8, step=0.01, value=[4.4, 4.65],
                                 marks={4.2: "4.2", 4.6: "4.6", 5.0: "5.0", 5.4: "5.4", 5.8: "5.8"},
                                 tooltip={"placement": "bottom"})], md=4),
        dbc.Col([html.Label("RAS", className="small"),
                 dcc.RangeSlider(id="r-ras", min=0, max=10, step=0.1, value=[8, 10],
                                 marks={i: str(i) for i in range(0, 11, 2)},
                                 tooltip={"placement": "bottom"})], md=4),
    ], className="mb-3"),
    hint, html.Div(id="r-out")], "Q2 · range query on nested fields: measurements.weight_lb, athletic.forty, athletic.ras")

rank_tab = html.Div([
    dbc.Row([
        dbc.Col(card("Most athletic prospects (RAS)", [
            dbc.Row([dbc.Col(dropdown("t-pos", pos_opts, "WR", clearable=False)),
                     dbc.Col(dropdown("t-year", year_opts, 2025, clearable=False))], className="g-2 mb-2"),
            dcc.Graph(id="t-graph", config={"displayModeBar": False}), html.Div(id="t-query")],
            "Q3 · ranking: sort by athletic.ras, top 10"), lg=6),
        dbc.Col(card("Earliest predicted rounds", [
            dbc.Row([dbc.Col(dropdown("p-year", [o for o in year_opts if o["value"] >= 2024], 2026, clearable=False)),
                     dbc.Col(dropdown("p-pos", pos_opts, None, placeholder="All positions"))], className="g-2 mb-2"),
            hint, html.Div(id="p-out")], "Q7 · ranking: sort by prediction.predicted_round, top 20"), lg=6),
    ]),
    card("EDGE pass-rush win rate", [
        dbc.Row([dbc.Col([html.Label("Minimum pass-rush win rate (%)", className="small"),
                          dcc.Slider(id="e-min", min=5, max=30, step=1, value=18,
                                     marks={i: str(i) for i in range(5, 31, 5)},
                                     tooltip={"placement": "bottom"})], md=8)], className="mb-2"),
        hint, html.Div(id="e-out")],
        "Q5 · range on a position-specific field (production.pass_rush_win_rate); final college season, min 150 rush snaps"),
])

trend_tab = html.Div([
    card("Average 40-yard dash and weight by class", [
        dbc.Row([dbc.Col(dropdown("a-pos", pos_opts, ["WR", "EDGE", "OT"], multi=True), md=8),
                 dbc.Col(html.Small("Up to 4 positions", className="text-muted"), md=4)], className="mb-2"),
        dbc.Row([dbc.Col(dcc.Graph(id="a-forty", config={"displayModeBar": False}), lg=6),
                 dbc.Col(dcc.Graph(id="a-weight", config={"displayModeBar": False}), lg=6)]),
        html.Div(id="a-query")], "Q4 · aggregation: $group by position and class, $avg"),
    card("Prospects per position across draft classes", [
        dcc.Graph(id="c-graph", config={"displayModeBar": False}), html.Div(id="c-query")],
        "Q6 · aggregation: $group by class and position, $sum"),
])

profile_tab = html.Div([
    card("Player profile", [
        dropdown("pr-select", q.name_options("Malik Nabers", 1), "malik-nabers-2024",
                 placeholder="Type a player name…", searchable=True, clearable=False),
        html.Div(id="pr-out", className="mt-3")],
        "Q8 · $match + $lookup into player_seasons, sorted by season"),
])

model_tab = html.Div([
    card("How accurate were the round predictions?", [
        dbc.Row([dbc.Col(dcc.Graph(id="m-mae", config={"displayModeBar": False}), lg=6),
                 dbc.Col(dcc.Graph(id="m-scatter", config={"displayModeBar": False}), lg=6)]),
        html.Div(id="m-query")],
        "Q9 · join: draft_results $lookup prospects; error = |predicted − actual| for 2024–2025 picks"),
    card("Schools ranked by early-round picks", [
        dbc.Row([dbc.Col([html.Label("Rounds", className="small"),
                          dcc.Slider(id="sc-round", min=1, max=3, step=1, value=1,
                                     marks={1: "Round 1", 2: "Rounds 1–2", 3: "Rounds 1–3"})], md=6)],
                className="mb-2"),
        dcc.Graph(id="sc-graph", config={"displayModeBar": False}), html.Div(id="sc-query")],
        "Q10 · aggregation + ranking: $group by school, $sort, $limit (2015–2025)"),
])

app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY], title="NFL Draft Prospect Explorer",
           suppress_callback_exceptions=True)
server = app.server


def header():
    try:
        stats = q.db_stats()
        counts = " · ".join(f"{v:,} {k.replace('_', ' ')}" for k, v in stats.items())
    except Exception as exc:  # database not reachable yet
        counts = f"MongoDB unavailable: {exc}"
    return html.Div([
        html.H2("NFL Draft Prospect Evaluation System", className="mb-0"),
        html.P(["MongoDB · ", html.Span(counts, id="db-counts")], className="text-muted mb-0"),
    ], className="py-3")


app.layout = dbc.Container([
    dcc.Location(id="url"),
    header(),
    dbc.Tabs(id="tabs", active_tab="search", className="mb-3", children=[
        dbc.Tab(search_tab, label="Search", tab_id="search"),
        dbc.Tab(range_tab, label="Measurables", tab_id="range"),
        dbc.Tab(rank_tab, label="Rankings", tab_id="rank"),
        dbc.Tab(trend_tab, label="Trends", tab_id="trend"),
        dbc.Tab(profile_tab, label="Player profile", tab_id="profile"),
        dbc.Tab(model_tab, label="Model check", tab_id="model"),
    ]),
], fluid=True, style={"maxWidth": "1400px"})


# ── callbacks ────────────────────────────────────────────────────────────────
@app.callback(Output("s-out", "children"), Input("s-name", "value"), Input("s-school", "value"),
              Input("s-pos", "value"), Input("s-year", "value"))
def run_search(name, school, pos, year):
    res = q.search_prospects(name, school, pos, year)
    return [table("s-table", res.rows, PROSPECT_COLS), query_view(res)]


@app.callback(Output("r-out", "children"), Input("r-pos", "value"), Input("r-years", "value"),
              Input("r-weight", "value"), Input("r-forty", "value"), Input("r-ras", "value"))
def run_range(pos, years, weight, forty, ras):
    res = q.range_prospects(weight, forty, ras, pos, years)
    return [table("r-table", res.rows, PROSPECT_COLS), query_view(res)]


@app.callback(Output("t-graph", "figure"), Output("t-query", "children"),
              Input("t-pos", "value"), Input("t-year", "value"))
def run_top_ras(pos, year):
    res = q.top_ras(pos, year, 10)
    rows = list(reversed(res.rows))
    fig = go.Figure(go.Bar(
        x=[r["athletic"]["ras"] for r in rows], y=[f"{r['name']} ({r['school']})" for r in rows],
        orientation="h", marker=dict(color=BLUE, cornerradius=4), text=[f"{r['athletic']['ras']:.2f}" for r in rows],
        textposition="outside", textfont=dict(color=TEXT),
        hovertemplate="%{y}<br>RAS %{x:.2f}<extra></extra>"))
    style_fig(fig, 380, xtitle="Relative Athletic Score (0–10)").update_xaxes(range=[0, 10.9])
    if not rows:
        fig.add_annotation(text="No RAS scores for this position and class", showarrow=False)
    return fig, query_view(res)


@app.callback(Output("p-out", "children"), Input("p-year", "value"), Input("p-pos", "value"))
def run_top_predicted(year, pos):
    res = q.top_predicted(year, 20, pos)
    cols = ["prediction.board_rank", "name", "pos_group", "school", "prediction.predicted_round",
            "athletic.ras", "draft.round", "draft.pick"]
    return [table("p-table", res.rows, cols, 10), query_view(res)]


@app.callback(Output("e-out", "children"), Input("e-min", "value"))
def run_edge(min_rate):
    res = q.edge_pass_rush(min_rate)
    cols = ["name", "school", "draft_year", "production.pass_rush_win_rate",
            "production.true_pass_set_pass_rush_win_rate", "production.snap_counts_pass_rush",
            "athletic.ras", "prediction.predicted_round", "draft.round", "draft.pick"]
    return [table("e-table", res.rows, cols, 10), query_view(res)]


@app.callback(Output("a-forty", "figure"), Output("a-weight", "figure"), Output("a-query", "children"),
              Input("a-pos", "value"))
def run_avg(positions):
    positions = (positions or ["WR"])[:4]
    res = q.avg_measurables(positions)
    figs = []
    for field, title in (("avg_forty", "Average 40-yard dash (s)"), ("avg_weight", "Average weight (lb)")):
        fig = go.Figure()
        for color, pos in zip(SERIES, positions):     # fixed slot order follows the selection order
            pts = [r for r in res.rows if r["pos_group"] == pos and r.get(field) is not None]
            fig.add_trace(go.Scatter(
                x=[r["draft_year"] for r in pts], y=[r[field] for r in pts], name=pos, mode="lines+markers",
                line=dict(color=color, width=2), marker=dict(size=8, line=dict(color="white", width=2)),
                customdata=[[r["prospects"], r["timed_forty"]] for r in pts],
                hovertemplate=f"{pos} %{{x}}<br>{title}: %{{y}}<br>%{{customdata[0]}} prospects"
                              f" (%{{customdata[1]}} timed)<extra></extra>"))
        figs.append(style_fig(fig, 340, ytitle=title))
    return figs[0], figs[1], query_view(res)


@app.callback(Output("c-graph", "figure"), Output("c-query", "children"), Input("tabs", "active_tab"))
def run_counts(tab):
    if tab != "trend":
        return no_update, no_update
    res = q.position_counts()
    years = sorted({r["draft_year"] for r in res.rows})
    grid = {(r["pos_group"], r["draft_year"]): r["prospects"] for r in res.rows}
    z = [[grid.get((p, y), 0) for y in years] for p in FIELD_POS]
    fig = go.Figure(go.Heatmap(z=z, x=years, y=FIELD_POS, colorscale=SEQ_BLUE, xgap=2, ygap=2,
                               colorbar=dict(title="Prospects", thickness=12),
                               hovertemplate="%{y} · %{x}<br>%{z} prospects<extra></extra>"))
    style_fig(fig, 420).update_yaxes(autorange="reversed", showgrid=False).update_xaxes(dtick=1, showgrid=False)
    return fig, query_view(res)


@app.callback(Output("pr-select", "options"), Input("pr-select", "search_value"), State("pr-select", "value"),
              State("pr-select", "options"))
def update_name_options(search, value, current):
    if not search or len(search) < 2:
        return no_update
    opts = q.name_options(search)
    if value and value not in {o["value"] for o in opts}:
        opts += [o for o in (current or []) if o["value"] == value]
    return opts


def stat_tile(label, value):
    return dbc.Col(html.Div([html.Div(label, className="small text-muted"),
                             html.Div(value if value not in (None, "") else "—", className="fs-4 fw-semibold")],
                            className="p-2 border rounded"), xs=6, md=3, lg=True)


@app.callback(Output("pr-out", "children"), Input("pr-select", "value"))
def run_profile(prospect_id):
    if not prospect_id:
        return html.P("Pick a player.", className="text-muted")
    res = q.player_profile(prospect_id)
    if not res.rows:
        return html.P("Not found.", className="text-muted")
    doc = res.rows[0]
    m, a = doc.get("measurements", {}), doc.get("athletic", {})
    pred, draft = doc.get("prediction", {}), doc.get("draft", {})
    fmt = lambda v, f="{:.2f}": f.format(v) if v is not None else None
    drafted = (f"Rd {draft['round']}, #{draft['pick']}" + (f" ({draft['team']})" if draft.get("team") else "")
               if draft.get("drafted") else ("Undrafted" if draft else None))
    tiles = dbc.Row([
        stat_tile("Height", feet(m.get("height_in"))), stat_tile("Weight", fmt(m.get("weight_lb"), "{:.0f} lb")),
        stat_tile("Arm", fmt(m.get("arm_in"), '{:.2f}"')), stat_tile("40 yd", fmt(a.get("forty"))),
        stat_tile("RAS", fmt(a.get("ras"))), stat_tile("Predicted round", fmt(pred.get("predicted_round"), "{:.1f}")),
        stat_tile("Drafted", drafted),
    ], className="g-2 mb-3")

    seasons = doc.get("seasons", [])
    grades = PRIMARY_GRADES.get(doc["pos_group"], [])
    fig = go.Figure()
    for color, (cat, key, label) in zip(SERIES, grades):
        pts = [s for s in seasons if s["stats"].get(cat, {}).get(key) is not None]
        fig.add_trace(go.Scatter(x=[s["season"] for s in pts], y=[s["stats"][cat][key] for s in pts],
                                 name=label, mode="lines+markers", line=dict(color=color, width=2),
                                 marker=dict(size=9, line=dict(color="white", width=2)),
                                 hovertemplate=f"{label} grade %{{y:.1f}}<br>%{{x}} season<extra></extra>"))
    style_fig(fig, 320, ytitle="PFF grade").update_xaxes(dtick=1)
    if len(grades) < 2:
        fig.update_layout(showlegend=False)

    season_rows = [{"season": s["season"], "team": s.get("team"), "position": s.get("position"),
                    "games": s.get("games"),
                    **{f"{cat}: {k.replace('_', ' ')}": v for cat, st in s["stats"].items()
                       for k, v in st.items() if k in ("yards", "touchdowns", "receptions", "sacks",
                                                        "total_pressures", "interceptions", "tackles",
                                                        "pass_break_ups", "pressures_allowed", "attempts")}}
                   for s in seasons]
    season_cols = list(dict.fromkeys(c for r in season_rows for c in r))
    production = doc.get("production", {})
    prod_items = [html.Li(f"{k.replace('_', ' ')}: {v:g}") for k, v in list(production.items())[:18]]

    return [
        html.H3(doc["name"], className="mb-0"),
        html.P(f"{doc['pos_group']} · {doc['school']} · {doc['draft_year']} draft class"
               + (f" · PFF id {doc['pff_player_id']}" if doc.get("pff_player_id") else ""), className="text-muted"),
        tiles,
        dbc.Row([
            dbc.Col([html.H6(f"PFF grade by season ({len(seasons)} seasons)"),
                     dcc.Graph(figure=fig, config={"displayModeBar": False}) if seasons else
                     html.P("No linked PFF season history.", className="text-muted")], lg=7),
            dbc.Col([html.H6("Final-season production (model inputs)"),
                     html.Ul(prod_items, className="small columns-2") if prod_items else
                     html.P("No production data.", className="text-muted")], lg=5),
        ]),
        html.H6("Season history", className="mt-3"),
        dash_table.DataTable(data=season_rows, columns=[{"name": c, "id": c} for c in season_cols],
                             style_table={"overflowX": "auto"},
                             style_cell={"fontFamily": "system-ui, sans-serif", "fontSize": 13,
                                         "padding": "6px 10px", "border": "none",
                                         "borderBottom": f"1px solid {GRID}"},
                             style_header={"fontWeight": 600, "backgroundColor": "#f7f7f7"}),
        query_view(res),
    ]


@app.callback(Output("m-mae", "figure"), Output("m-scatter", "figure"), Output("m-query", "children"),
              Input("tabs", "active_tab"))
def run_model(tab):
    if tab != "model":
        return no_update, no_update, no_update
    res = q.model_accuracy()
    rows = sorted(res.rows, key=lambda r: r["mae"], reverse=True)
    mae = go.Figure(go.Bar(
        x=[r["mae"] for r in rows], y=[r["pos_group"] for r in rows], orientation="h",
        marker=dict(color=BLUE, cornerradius=4), text=[f"{r['mae']:.2f}" for r in rows], textposition="outside",
        customdata=[[r["players"], r["within_one_pct"]] for r in rows],
        hovertemplate="%{y}: MAE %{x:.2f} rounds<br>%{customdata[0]} drafted players"
                      "<br>%{customdata[1]}% within one round<extra></extra>"))
    style_fig(mae, 380, xtitle="Mean absolute error (rounds)").update_layout(
        title=dict(text="Error by position, 2024–2025", font=dict(size=14)))
    pairs = q.prediction_pairs()
    scatter = go.Figure()
    scatter.add_trace(go.Scatter(x=[1, 7], y=[1, 7], mode="lines", line=dict(color=MUTED, dash="dot", width=1),
                                 hoverinfo="skip", showlegend=False))
    scatter.add_trace(go.Scatter(
        x=[p["actual"] for p in pairs], y=[p["predicted"] for p in pairs], mode="markers",
        marker=dict(color=BLUE, size=8, opacity=0.55, line=dict(color="white", width=1)),
        text=[f"{p['name']} ({p['pos_group']}, {p['draft_year']})" for p in pairs],
        hovertemplate="%{text}<br>Actual round %{x} · predicted %{y:.1f}<extra></extra>", showlegend=False))
    style_fig(scatter, 380, xtitle="Actual round", ytitle="Predicted round").update_layout(
        title=dict(text=f"Predicted vs actual ({len(pairs)} drafted players)", font=dict(size=14)))
    scatter.update_xaxes(dtick=1, range=[0.5, 7.5]).update_yaxes(range=[0.5, 8.2])
    return mae, scatter, query_view(res)


@app.callback(Output("sc-graph", "figure"), Output("sc-query", "children"), Input("sc-round", "value"))
def run_schools(max_round):
    res = q.school_draft_capital((2015, 2025), max_round, 15)
    rows = list(reversed(res.rows))
    fig = go.Figure(go.Bar(
        x=[r["picks"] for r in rows], y=[r["school"] for r in rows], orientation="h",
        marker=dict(color=BLUE, cornerradius=4), text=[r["picks"] for r in rows], textposition="outside",
        customdata=[[r["best_pick"], r["position_groups"]] for r in rows],
        hovertemplate="%{y}: %{x} picks<br>Highest pick #%{customdata[0]}"
                      "<br>%{customdata[1]} position groups<extra></extra>"))
    style_fig(fig, 460, xtitle="Picks")
    return fig, query_view(res)


@app.callback(Output("pr-select", "value"), Output("pr-select", "options", allow_duplicate=True),
              Output("tabs", "active_tab"),
              Input("s-table", "active_cell"), Input("r-table", "active_cell"),
              Input("p-table", "active_cell"), Input("e-table", "active_cell"),
              prevent_initial_call=True)
def open_profile(*cells):
    cell = dict(zip(["s-table", "r-table", "p-table", "e-table"], cells)).get(ctx.triggered_id)
    if not cell or not cell.get("row_id"):
        return no_update, no_update, no_update
    pid = cell["row_id"]
    doc = get_db().prospects.find_one(
        {"_id": pid}, {"name": 1, "pos_group": 1, "school": 1, "draft_year": 1})
    label = f"{doc['name']} · {doc['pos_group']} · {doc['school']} · {doc['draft_year']}"
    return pid, [{"label": label, "value": pid}], "profile"


TAB_IDS = {"search", "range", "rank", "trend", "profile", "model"}


@app.callback(Output("tabs", "active_tab", allow_duplicate=True),
              Output("pr-select", "value", allow_duplicate=True),
              Output("pr-select", "options", allow_duplicate=True),
              Input("url", "hash"), Input("url", "search"), prevent_initial_call="initial_duplicate")
def deep_link(hash_, search):
    """Deep links for demos: /#trend, /?player=malik-nabers-2024#profile"""
    tab = (hash_ or "").lstrip("#")
    player = dict(p.split("=", 1) for p in (search or "").lstrip("?").split("&") if "=" in p).get("player")
    opts = no_update
    if player:
        doc = get_db().prospects.find_one({"_id": player}, {"name": 1, "pos_group": 1, "school": 1, "draft_year": 1})
        if doc:
            opts = [{"label": f"{doc['name']} · {doc['pos_group']} · {doc['school']} · {doc['draft_year']}",
                     "value": player}]
        else:
            player = None
    return (tab if tab in TAB_IDS else no_update), (player or no_update), opts
