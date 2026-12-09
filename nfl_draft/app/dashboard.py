"""Dash web UI for the NFL Draft MongoDB database.

    python -m nfl_draft.app          → http://localhost:8050

Pages
    /                 Big Board   one class, filter by position and player/school
    /player/<id>      Player      measurables, athletic percentiles, production, career, comps
    /model            Model       predicted vs actual draft round, by position

Every page reads MongoDB through nfl_draft.db.queries and shows the query it ran.
"""
import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, State, dcc, html, no_update

from nfl_draft.app import board, model, player
from nfl_draft.db import queries as q

app = Dash(__name__, title="NFL Draft · Prospect Board", suppress_callback_exceptions=True,
           external_stylesheets=[
               dbc.themes.BOOTSTRAP,
               "https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@500;600;700"
               "&family=IBM+Plex+Sans:wght@400;500;600&display=swap"])
server = app.server

app.layout = html.Div([
    dcc.Location(id="url", refresh="callback-nav"),
    html.Div([
        dcc.Link([html.Img(src="/assets/nfl-logo.svg", alt="NFL", className="brand-logo"),
                  html.Div([html.Div("NFL Draft", className="brand-eyebrow"),
                            html.Div("Prospect Board", className="brand-title")])], href="/", className="brand"),
        html.Nav([dcc.Link("Big Board", href="/", className="nav-link-item active", id="nav-board"),
                  dcc.Link("Model Evaluation", href="/model", className="nav-link-item", id="nav-model")],
                 className="page-nav"),
        html.Div(dcc.Dropdown(id="find-player", placeholder="Find a player…", searchable=True, clearable=True,
                              options=[]), className="find-player"),
        html.Span(id="db-badge", className="data-updated"),
    ], className="app-bar"),
    html.Div(className="app-stripe"),
    html.Div(id="page", className="page"),
    html.Footer("DS 5760 student project. Not affiliated with or endorsed by the National Football League. "
                "NFL shield is a trademark of the NFL.", className="app-footer"),
])


@app.callback(Output("page", "children"), Output("nav-board", "className"), Output("nav-model", "className"),
              Input("url", "pathname"))
def route(path):
    path = path or "/"
    on, off = "nav-link-item active", "nav-link-item"
    if path.startswith("/player/"):
        return player.layout(path.split("/player/", 1)[1].strip("/")), off, off
    if path.rstrip("/") == "/model":
        return model.layout(), off, on
    return board.layout(), on, off


@app.callback(Output("db-badge", "children"), Input("url", "pathname"))
def badge(_):
    s = q.db_stats()
    return f"MongoDB · {s['prospects']:,} prospects · {s['player_seasons']:,} PFF seasons"


@app.callback(Output("find-player", "options"), Input("find-player", "search_value"),
              State("find-player", "value"))
def search_players(text, value):
    if not text or len(text.strip()) < 2:
        return no_update
    return q.name_options(text)


@app.callback(Output("url", "pathname"), Output("find-player", "value"),
              Input("find-player", "value"), prevent_initial_call=True)
def go_to_player(pid):
    if not pid:
        return no_update, no_update
    return f"/player/{pid}", None
