"""Big Board: one draft class, filterable by position and name/school, linked to player pages."""
import dash_bootstrap_components as dbc
from dash import Input, Output, callback, dcc, html

from nfl_draft.app import theme as t
from nfl_draft.db import queries as q
from nfl_draft.db.normalize import POS_GROUPS

FIELD_POS = [p for p in POS_GROUPS if p != "ST"]
DEFAULT_YEAR = 2026

COLUMNS = [("rank", "#", "int"), ("pos_rank", "Pos Rk", "text"), ("player", "Player", "link"),
           ("pos", "Pos", "text"), ("school", "School", "text"), ("ht", "Ht", "text"), ("wt", "Wt", "int"),
           ("arm", "Arm", "text"), ("forty", "40", "num2"), ("vert", "Vert", "num1"), ("broad", "Broad", "text"),
           ("ras", "RAS", "num2"), ("proj", "Proj Rd", "num1"), ("rd", "Rd", "int"), ("pick", "Pick", "int")]


def layout():
    years = q.class_years()
    return html.Div([
        html.Div([
            html.Div([html.H1("Big Board", className="page-title"),
                      html.Div("Prospects ranked by projected draft round, with combine measurables.",
                               className="page-sub")]),
        ], className="page-head"),
        html.Div([
            dbc.Row([
                dbc.Col([html.Label("Draft class", className="field-label"),
                         dcc.Dropdown(id="bb-year", options=years, value=DEFAULT_YEAR, clearable=False,
                                      persistence=True, persistence_type="session")], md=2, xs=6),
                dbc.Col([html.Label("Position", className="field-label"),
                         dbc.RadioItems(id="bb-pos", className="segmented", inputClassName="btn-check",
                                        labelClassName="btn", labelCheckedClassName="active", value="ALL",
                                        persistence=True, persistence_type="session",
                                        options=[{"label": "All", "value": "ALL"}] +
                                                [{"label": p, "value": p} for p in FIELD_POS])], md=7, xs=12),
                dbc.Col([html.Label("Search", className="field-label"),
                         dcc.Input(id="bb-text", type="text", placeholder="Player or school", debounce=0.3,
                                   className="text-input", persistence=True, persistence_type="session")],
                        md=3, xs=6),
            ], className="g-3 align-items-end"),
            html.Div(id="bb-footer", className="control-footer"),
        ], className="surface control-panel"),
        html.Div(id="bb-table", className="surface table-card"),
    ])


def _row(i, pos_i, r):
    m, a = r.get("measurements", {}), r.get("athletic", {})
    p, d = r.get("prediction", {}), r.get("draft", {})
    drafted = d.get("drafted")
    return {"rank": i, "pos_rank": f"{r['pos_group']}{pos_i}", "id": r["_id"],
            "player": f"[{r['name']}](/player/{r['_id']})", "pos": r["pos_group"], "school": r.get("school"),
            "ht": t.height_scout(m.get("height_in")), "wt": m.get("weight_lb"), "arm": t.inches_frac(m.get("arm_in")),
            "forty": a.get("forty"), "vert": a.get("vertical"), "broad": t.feet_inches(a.get("broad_jump")),
            "ras": a.get("ras"), "proj": p.get("predicted_round"),
            "rd": d.get("round") if drafted else None, "pick": d.get("pick") if drafted else None}


@callback(Output("bb-table", "children"), Output("bb-footer", "children"),
          Input("bb-year", "value"), Input("bb-pos", "value"), Input("bb-text", "value"))
def render(year, pos, text):
    year = year or DEFAULT_YEAR
    # Ranks come from the whole class so they hold when the table is filtered.
    overall, by_pos, seen = {}, {}, {}
    for i, r in enumerate(q.big_board(year).rows, 1):
        seen[r["pos_group"]] = seen.get(r["pos_group"], 0) + 1
        overall[r["_id"]], by_pos[r["_id"]] = i, seen[r["pos_group"]]
    result = q.big_board(year, None if pos in (None, "ALL") else pos, text)
    rows = [_row(overall[r["_id"]], by_pos[r["_id"]], r) for r in result.rows]

    has_proj = any(r["proj"] is not None for r in rows)
    has_draft = any(r["pick"] is not None for r in rows)
    cols = [c for c in COLUMNS if (c[0] != "proj" or has_proj) and (c[0] not in ("rd", "pick") or has_draft)]
    ranked_by = ("model board rank" if has_proj else "draft pick" if has_draft else "name")

    footer = [html.Span([html.B(f"{len(rows):,}"), f" prospects · {year} class · ordered by {ranked_by}"],
                        className="count"),
              t.query_view(result)]
    if not rows:
        return html.Div("No prospects match these filters.", className="empty-state"), footer
    return t.data_table("bb-grid", rows, cols), footer
