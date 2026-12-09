"""Model Evaluation: predicted round vs the round each prospect was actually drafted, by position."""
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from nfl_draft.app import theme as t
from nfl_draft.app.board import FIELD_POS
from nfl_draft.db import queries as q

YEARS = (2024, 2025)                       # classes with both a model prediction and a draft result
CLASS_COLORS = {2024: t.NAVY, 2025: t.RED}


def layout():
    return html.Div([
        html.Div([html.H1("Model Evaluation", className="page-title"),
                  html.Div("Each drafted prospect's predicted round against the round they were actually taken.",
                           className="page-sub")], className="page-head"),
        html.Div([
            html.Label("Position", className="field-label"),
            dbc.RadioItems(id="me-pos", className="segmented", inputClassName="btn-check", labelClassName="btn",
                           labelCheckedClassName="active", value="ALL", persistence=True,
                           persistence_type="session",
                           options=[{"label": "All", "value": "ALL"}] +
                                   [{"label": p, "value": p} for p in FIELD_POS]),
        ], className="surface control-panel"),
        html.Div(id="me-body"),
    ])


def _jitter(i):
    """Deterministic horizontal spread so players in the same round don't stack."""
    return ((i * 0.6180339887) % 1 - 0.5) * 0.5


def _fig(rows):
    fig = go.Figure()
    fig.add_shape(type="line", x0=0.5, y0=0.5, x1=7.5, y1=7.5, line=dict(color=t.LINE_STRONG, width=2, dash="dash"))
    fig.add_annotation(x=7.4, y=7.4, text="Perfect prediction", showarrow=False, xanchor="right", yanchor="bottom",
                       font=dict(color=t.MUTED, size=11))
    for year in YEARS:
        pts = [(i, r) for i, r in enumerate(rows) if r["draft_year"] == year]
        if not pts:
            continue
        fig.add_trace(go.Scatter(
            x=[r["actual"] + _jitter(i) for i, r in pts], y=[r["predicted"] for _, r in pts],
            mode="markers", name=f"{year} class",
            marker=dict(size=9, color=CLASS_COLORS[year], opacity=0.8, line=dict(color="#ffffff", width=1)),
            customdata=[[r["name"], r["pos_group"], r.get("school") or "", r["actual"], r.get("pick")]
                        for _, r in pts],
            hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]} · %{customdata[2]}<br>"
                          "Predicted round %{y:.2f}<br>Drafted round %{customdata[3]}, pick %{customdata[4]}"
                          "<extra></extra>"))
    t.style_fig(fig, 540, dict(l=56, r=20, t=36, b=52))
    ticks = list(range(1, 8))
    fig.update_xaxes(title="Actual draft round", range=[0.5, 7.5], tickvals=ticks, showgrid=False)
    fig.update_yaxes(title="Predicted round", range=[0.5, 7.5], tickvals=ticks, showgrid=True)
    fig.update_layout(legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))
    return fig


def _stats(rows):
    errors = [abs(r["predicted"] - r["actual"]) for r in rows]
    n = len(errors)
    tiles = [("Drafted prospects", f"{n:,}"),
             ("Mean absolute error", f"{sum(errors) / n:.2f} rounds"),
             ("Within one round", f"{100 * sum(e <= 1 for e in errors) / n:.0f}%")]
    return html.Div([html.Div([html.Div(v, className="me-value"), html.Div(k, className="me-label")],
                              className="surface me-tile") for k, v in tiles], className="me-strip")


@callback(Output("me-body", "children"), Input("me-pos", "value"))
def render(pos):
    result = q.prediction_pairs(None if pos in (None, "ALL") else pos, YEARS)
    if not result.rows:
        return html.Div("No drafted prospects with a model prediction at this position.", className="empty-state")
    return html.Div([
        _stats(result.rows),
        html.Div([
            t.card_head("Predicted vs actual round",
                        "Points above the dashed line went earlier than the model predicted; below it, later."),
            dcc.Graph(figure=_fig(result.rows), config=t.GRAPH_CONFIG, style={"height": "540px"}),
            t.query_view(result),
        ], className="surface chart-card"),
    ])
