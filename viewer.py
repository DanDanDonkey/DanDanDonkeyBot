"""Read-only map viewer: one self-contained HTML page per forecast.

The layout follows the public Guesstimate models: the map is a grid of cards split into
labelled sections (past cases, each route, adjustments, result). Inside the past-cases
section each case or era gets its own column, so the reference class reads like a
table. Arrows run straight from each card to the formulas that use it. Each card shows
the simulated value, its 90% range and a histogram; judgment cards also show how much
of the forecast's spread they explain. Click a card for its assumption, evidence or
source, and each model's value.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from gmap import formula_names

_TEMPLATE = (Path(__file__).parent / "viewer_template.html").read_text()

MAX_COLS = 6          # wrap a section row onto a new line past this many cards
DEFAULT_SECTION = "Map"


def _section_grid(nodes: list[dict], deps: dict[str, list[str]]) -> tuple[dict, int, int, list[str]]:
    """Place one section's cards: rows by depth inside the section, groups as columns."""
    ids = {n["id"] for n in nodes}
    depth: dict[str, int] = {}

    def local_depth(nid: str) -> int:
        if nid not in depth:
            inside = [d for d in deps[nid] if d in ids]
            depth[nid] = 0 if not inside else 1 + max(local_depth(d) for d in inside)
        return depth[nid]

    groups: list[str] = []
    for n in nodes:
        if n.get("group") and str(n["group"]) not in groups:
            groups.append(str(n["group"]))
    levels: dict[int, list[dict]] = {}
    for n in nodes:
        levels.setdefault(local_depth(n["id"]), []).append(n)

    pos: dict[str, list[int]] = {}
    row = 0
    free_from = len(groups)
    per_line = max(1, MAX_COLS - free_from) if groups else MAX_COLS
    for lv in sorted(levels):
        grouped = [n for n in levels[lv] if n.get("group")]
        loose = [n for n in levels[lv] if not n.get("group")]
        stack: dict[int, int] = {}  # grouped cards at the same depth stack in their column
        for n in grouped:
            col = groups.index(str(n["group"]))
            pos[n["id"]] = [row + stack.get(col, 0), col]
            stack[col] = stack.get(col, 0) + 1
        for i, n in enumerate(loose):
            pos[n["id"]] = [row + i // per_line, free_from + i % per_line]
        row += max([*stack.values(), math.ceil(len(loose) / per_line) if loose else 0, 1])
    width = 1 + max(c for _, c in pos.values())
    return pos, row, width, groups


def _layout(m: dict) -> dict:
    """Grid positions for the whole map.

    Sections are stacked top to bottom in the order they first appear. The two sections
    holding the map's "routes" share a band, side by side, like the two branches of the
    refugee model, so neither route's arrows cut across the other.

    Returns {"deps": {id: [ids it uses]}, "pos": {id: [row, col]},
             "bands": [{"row", "rows", "sections": [{"name", "col", "width", "groups"}]}]}.
    """
    nodes = m["nodes"]
    deps = {
        n["id"]: sorted(formula_names(n["formula"])) if n["kind"] == "formula" else []
        for n in nodes
    }
    section_of = {n["id"]: str(n.get("section") or DEFAULT_SECTION) for n in nodes}
    order: list[str] = []
    for n in nodes:
        if section_of[n["id"]] not in order:
            order.append(section_of[n["id"]])
    bands = [[sec] for sec in order]
    routes = m.get("routes") or []
    if len(routes) == 2 and all(r in section_of for r in routes):
        sa, sb = section_of[routes[0]], section_of[routes[1]]
        if sa != sb:
            bands = [b for b in bands if b != [sb]]
            next(b for b in bands if b[0] == sa).append(sb)

    pos: dict[str, list[int]] = {}
    out_bands = []
    row = 0
    for band in bands:
        col = 0
        rows = 0
        secs = []
        for sec in band:
            members = [n for n in nodes if section_of[n["id"]] == sec]
            local, height, width, groups = _section_grid(members, deps)
            for nid, (r, c) in local.items():
                pos[nid] = [row + r, col + c]
            secs.append({"name": sec, "col": col, "width": width,
                         "groups": [[col + i, g] for i, g in enumerate(groups)]})
            col += width
            rows = max(rows, height)
        out_bands.append({"row": row, "rows": rows, "sections": secs})
        row += rows
    return {"deps": {k: v for k, v in deps.items() if v}, "pos": pos, "bands": out_bands}


def render_html(record: dict) -> str:
    data = {**record, "_layout": _layout(record["final_map"])}
    payload = json.dumps(data, default=str).replace("</", "<\\/")
    title = (record.get("question", {}).get("title") or "Forecast map").replace("<", "&lt;")
    return _TEMPLATE.replace("__TITLE__", title).replace("__DATA__", payload)


def save_map(record: dict, slug: str, folder: str = "reports/maps") -> tuple[str, str]:
    os.makedirs(folder, exist_ok=True)
    json_path = os.path.join(folder, f"{slug}.json")
    html_path = os.path.join(folder, f"{slug}.html")
    with open(json_path, "w") as f:
        json.dump(record, f, indent=1, default=str)
    with open(html_path, "w") as f:
        f.write(render_html(record))
    return json_path, html_path
