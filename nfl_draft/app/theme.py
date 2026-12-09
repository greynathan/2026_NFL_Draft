"""Shared theme, formatting and layout helpers (matches assets/style.css)."""
import json
import math

import plotly.graph_objects as go
from dash import dash_table, dcc, html

# ── Palette ──────────────────────────────────────────────────────────────────
NAVY, RED = "#013369", "#d50a0a"          # NFL shield colors
TEXT, MUTED, FAINT = "#0b1a2e", "#5b6577", "#8a93a3"
LINE, LINE_STRONG = "#e3e6eb", "#cfd4dc"
GRID = "#edf0f4"
FONT = "IBM Plex Sans, Segoe UI, Helvetica, Arial, sans-serif"

# Percentile tiers (higher = better for the player)
TIERS = [(90, "Elite", "#1f6fb2"), (70, "Abv Avg", "#2f86c9"), (30, "Avg", "#5a5a60"),
         (10, "Below Avg", "#d97a2b"), (0, "Poor", "#c0392b")]

GRAPH_CONFIG = {"displayModeBar": False, "responsive": True}
_TEMPLATE = go.layout.Template(layout=dict(
    font=dict(family=FONT, color=TEXT, size=12),
    xaxis=dict(gridcolor=GRID, linecolor=LINE_STRONG, zerolinecolor=LINE_STRONG,
               tickfont=dict(color=MUTED, size=11), title=dict(font=dict(color=MUTED, size=12))),
    yaxis=dict(gridcolor=GRID, linecolor=LINE_STRONG, zerolinecolor=LINE_STRONG,
               tickfont=dict(color=MUTED, size=11), title=dict(font=dict(color=MUTED, size=12))),
    legend=dict(font=dict(color=MUTED, size=11), bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="#ffffff", bordercolor=LINE_STRONG, font=dict(family=FONT, color=TEXT)),
))


def style_fig(fig, height, margin=None):
    fig.update_layout(template=_TEMPLATE, height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=margin or dict(l=44, r=16, t=10, b=36))
    return fig


def tier(pct):
    for cut, name, color in TIERS:
        if pct >= cut:
            return name, color
    return TIERS[-1][1:]


def missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


# ── Number formats ───────────────────────────────────────────────────────────
_EIGHTHS = {0: "", 1: "⅛", 2: "¼", 3: "⅜", 4: "½", 5: "⅝", 6: "¾", 7: "⅞"}


def _split_eighths(inches):
    e = round(float(inches) * 8)
    return e // 8, e % 8


def height_ft(inches):
    """72.25 → 6'0¼\""""
    if missing(inches):
        return None
    whole, eighth = _split_eighths(inches)
    return f"{whole // 12}'{whole % 12}{_EIGHTHS[eighth]}\""


def height_scout(inches):
    """72.25 → '6002' (feet, inches, eighths): sorts correctly as text."""
    if missing(inches):
        return None
    whole, eighth = _split_eighths(inches)
    return f"{whole // 12}{whole % 12:02d}{eighth}"


def inches_frac(inches):
    """32.375 → 32⅜\""""
    if missing(inches):
        return None
    whole, eighth = _split_eighths(inches)
    return f"{whole}{_EIGHTHS[eighth]}\""


def feet_inches(inches):
    """Broad jump 129 → 10'9\""""
    if missing(inches):
        return None
    v = round(float(inches))
    return f"{v // 12}'{v % 12}\""


def num(fmt):
    return lambda v: None if missing(v) else fmt.format(v)


# ── Layout pieces ────────────────────────────────────────────────────────────
def section(title, sub=None):
    return html.Div([title, html.Span(sub, className="section-sub") if sub else None], className="section-title")


def card_head(title, sub=None):
    return html.Div([html.Span(title), html.Span(sub, className="card-sub") if sub else None], className="card-head")


def chip(value, label="", gold=False):
    return html.Span([html.B(value), label], className="chip chip-gold" if gold else "chip")


def tier_tag(pct, tip):
    if missing(pct):
        return None
    pct = round(pct)
    name, color = tier(pct)
    return html.Span(f"{name} · {pct}", className="tag meas-tag", title=tip, style={"background": color})


def ordinal(n):
    n = int(round(n))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def compact_json(o, indent=0, width=72):
    """JSON that keeps short objects and arrays on one line (readable on a projector)."""
    flat = json.dumps(o, default=str, separators=(", ", ": "))
    if len(flat) + indent <= width or not isinstance(o, (dict, list)) or not o:
        return flat
    pad, inner = " " * indent, " " * (indent + 2)
    if isinstance(o, dict):
        items = [f"{inner}{json.dumps(k)}: {compact_json(v, indent + 2, width).lstrip()}" for k, v in o.items()]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    items = [inner + compact_json(v, indent + 2, width).lstrip() for v in o]
    return "[\n" + ",\n".join(items) + f"\n{pad}]"


def mongo_code(result):
    """mongosh-style text of the query a QueryResult ran."""
    dump = compact_json
    if result.operation == "aggregate":
        return f"db.{result.collection}.aggregate({dump(result.spec['pipeline'])})"
    s = result.spec
    args = dump(s["filter"]) + (f", {json.dumps(s['projection'])}" if "projection" in s else "")
    code = f"db.{result.collection}.find({args})"
    if "sort" in s:
        code += f"\n  .sort({json.dumps(s['sort'])})"
    if "limit" in s:
        code += f"\n  .limit({s['limit']})"
    return code


def query_view(results, caption=None, id_=None):
    """Collapsed panel showing the MongoDB query (or queries) behind a visualization."""
    results = results if isinstance(results, (list, tuple)) else [results]
    ops = " + ".join(f"{r.collection}.{r.operation}" for r in results)
    blocks = []
    for i, r in enumerate(results, 1):
        title = f"// {i}. {r.title}\n" if len(results) > 1 else f"// {r.title}\n"
        blocks.append(dcc.Markdown(f"```javascript\n{title}{mongo_code(r)}\n```", className="query-code"))
    return html.Details([html.Summary(["MongoDB query · ", html.Code(ops)]),
                         html.Div(caption, className="query-caption") if caption else None, *blocks],
                        className="query-view", **({"id": id_} if id_ else {}))


def data_table(id_, rows, columns, page_size=50, sort_by=None):
    """Board-style table. columns: (field, header, kind), kind in text | link | int | num1 | num2."""
    fmt = {"int": dash_table.Format.Format(precision=0, scheme=dash_table.Format.Scheme.fixed),
           "num1": dash_table.Format.Format(precision=1, scheme=dash_table.Format.Scheme.fixed),
           "num2": dash_table.Format.Format(precision=2, scheme=dash_table.Format.Scheme.fixed)}
    cols = []
    for field, header, kind in columns:
        c = {"name": header, "id": field}
        if kind == "link":
            c["presentation"] = "markdown"
        elif kind in fmt:
            c.update(type="numeric", format=fmt[kind])
        cols.append(c)
    left = [f for f, _, k in columns if k in ("text", "link")]
    return dash_table.DataTable(
        id=id_, columns=cols, data=rows, page_size=page_size, sort_action="native", sort_by=sort_by or [],
        markdown_options={"link_target": "_self"}, cell_selectable=False, style_as_list_view=True,
        style_table={"overflowX": "auto"},
        style_header={"backgroundColor": "transparent", "color": MUTED, "fontWeight": 600, "fontSize": "11px",
                      "textTransform": "uppercase", "letterSpacing": "0.05em", "border": "none",
                      "borderBottom": f"2px solid {NAVY}", "fontFamily": FONT},
        style_cell={"backgroundColor": "transparent", "color": TEXT, "fontFamily": FONT, "fontSize": "13px",
                    "border": "none", "borderBottom": f"1px solid {LINE}", "padding": "8px 10px",
                    "textAlign": "right", "whiteSpace": "nowrap"},
        style_cell_conditional=[{"if": {"column_id": f}, "textAlign": "left"} for f in left],
        css=[{"selector": ".dash-cell-value a, td a", "rule": f"color: {NAVY}; font-weight: 600; text-decoration: none;"},
             {"selector": "td a:hover", "rule": f"color: {RED}; text-decoration: underline;"},
             {"selector": "td p", "rule": "margin: 0;"}])
