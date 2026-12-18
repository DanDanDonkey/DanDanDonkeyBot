"""Read-only map viewer: one self-contained HTML page per forecast.

Cards are laid out like a Guesstimate sheet: assumptions on the left, formulas to the
right of what they depend on, arrows between them. Each card shows the simulated value,
its 90% range and a histogram; inputs show how much they influence the forecast.
Click a card for the assumption, evidence, past cases and each model's value.
"""
from __future__ import annotations

import json
import os

from gmap import formula_names

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#1d2433; --muted:#667085; --line:#d0d5dd;
          --input:#2f6fde; --formula:#7a5af8; --hot:#e8590c; --ok:#12b76a; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--ink); }
  header { padding:20px 28px; background:#fff; border-bottom:1px solid var(--line); }
  header h1 { font-size:18px; margin:0 0 6px; }
  header .forecast { font-size:22px; font-weight:650; }
  header a { color:var(--input); }
  .meta { color:var(--muted); font-size:13px; margin-top:4px; }
  #board { position:relative; display:flex; gap:56px; padding:28px; overflow-x:auto; align-items:flex-start; }
  #arrows { position:absolute; left:0; top:0; pointer-events:none; overflow:visible; }
  .col { display:flex; flex-direction:column; gap:18px; min-width:230px; z-index:1; }
  .col h2 { font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:0 0 -6px; }
  .card { width:230px; background:var(--card); border:1px solid var(--line); border-left:4px solid var(--input);
          border-radius:8px; padding:10px 12px; cursor:pointer; box-shadow:0 1px 2px rgba(16,24,40,.05); }
  .card.formula { border-left-color:var(--formula); }
  .card.output { outline:2px solid var(--ink); }
  .card.contested { border-left-color:var(--hot); }
  .card.selected { box-shadow:0 0 0 3px rgba(47,111,222,.25); }
  .card .label { font-weight:600; font-size:13px; }
  .card .value { font-size:20px; font-weight:650; margin-top:2px; }
  .card .range { color:var(--muted); font-size:12px; }
  .card svg.hist { display:block; margin:6px 0 4px; }
  .card .foot { color:var(--muted); font-size:11.5px; font-family:ui-monospace, SFMono-Regular, Menlo, monospace; word-break:break-word; }
  .infl { height:4px; background:#eef2f6; border-radius:2px; margin-top:6px; }
  .infl > div { height:4px; border-radius:2px; background:var(--input); }
  .tag { display:inline-block; font-size:10.5px; padding:1px 6px; border-radius:9px; background:#fff1e7; color:var(--hot); margin-left:4px; }
  #detail { position:fixed; right:0; top:0; bottom:0; width:420px; max-width:92vw; background:#fff; border-left:1px solid var(--line);
            padding:20px; overflow-y:auto; transform:translateX(100%); transition:transform .15s; z-index:5; }
  #detail.open { transform:none; }
  #detail h3 { margin:0 0 8px; font-size:16px; }
  #detail .close { float:right; cursor:pointer; color:var(--muted); border:0; background:none; font-size:18px; }
  .sec { padding:0 28px 28px; max-width:1100px; }
  .sec h2 { font-size:15px; margin:22px 0 8px; }
  .box { background:#fff; border:1px solid var(--line); border-radius:8px; padding:12px 14px; }
  .box p, .box li { margin:4px 0; }
  .flag { color:var(--hot); }
  details summary { cursor:pointer; color:var(--input); }
  pre { white-space:pre-wrap; font-size:12.5px; }
  table { border-collapse:collapse; width:100%; font-size:13px; }
  td, th { border-bottom:1px solid #eef2f6; padding:5px 6px; text-align:left; vertical-align:top; }
  .legend { color:var(--muted); font-size:12.5px; padding:0 28px; }
  .legend span { display:inline-block; width:10px; height:10px; border-radius:2px; margin:0 4px 0 12px; vertical-align:middle; }
</style>
</head>
<body>
<header>
  <h1 id="title"></h1>
  <div class="forecast" id="forecast"></div>
  <div class="meta" id="meta"></div>
</header>
<div class="legend">
  <span style="background:var(--input)"></span>assumption
  <span style="background:var(--formula)"></span>formula
  <span style="background:var(--hot)"></span>debated
  &nbsp;&middot;&nbsp; bar under an assumption = how much of the forecast's spread it explains. Click a card for details.
</div>
<div id="board"><svg id="arrows"></svg></div>
<div class="sec" id="sections"></div>
<aside id="detail"><button class="close" onclick="closeDetail()">&times;</button><div id="detail-body"></div></aside>
<script id="data" type="application/json">__DATA__</script>
<script>
const R = JSON.parse(document.getElementById('data').textContent);
const M = R.final_map, Q = R.question, STATS = R.node_stats, HIST = R.histograms, SENS = R.sensitivity || {};
const DEPS = R._deps, LEVEL = R._levels;
const contested = new Set((R.contested || []).map(c => c.node));
const outputs = new Set(Q.type === 'multiple_choice' ? Object.values(M.outputs || {}) : [M.output]);
const byId = Object.fromEntries(M.nodes.map(n => [n.id, n]));

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === 'class') e.className = v; else e.setAttribute(k, v); }
  for (const k of kids) if (k != null) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
function isProb(n) {
  const s = STATS[n.id];
  if (n.kind === 'input') return ['probability', 'bernoulli'].includes(n.dist.type);
  if (s.p5 < 0 || s.p95 > 1) return false;
  if (outputs.has(n.id) && (Q.type === 'binary' || Q.type === 'multiple_choice')) return true;
  return /^P\(/.test(n.label || '') || /(^|_)p_|prob|chance|share|rate/i.test(n.id + ' ' + (n.label || ''));
}
function fmt(x) {
  const a = Math.abs(x);
  if (a !== 0 && (a >= 1e6 || a < 1e-3)) return x.toExponential(2);
  if (a >= 100) return x.toLocaleString(undefined, {maximumFractionDigits: 0});
  return Number(x.toPrecision(3)).toString();
}
function fmtv(n, x) { return isProb(n) ? (x * 100).toFixed(1) + '%' : fmt(x); }
function distText(d) {
  if (!d) return '';
  switch (d.type) {
    case 'point': return fmt(d.value);
    case 'normal': case 'lognormal': return `${d.type} ${fmt(d.p5)} to ${fmt(d.p95)}`;
    case 'probability': return `${(d.p5 * 100).toFixed(0)}% to ${(d.p95 * 100).toFixed(0)}%`;
    case 'bernoulli': return `event, ${(d.p * 100).toFixed(0)}% chance`;
    case 'uniform': return `flat ${fmt(d.low)} to ${fmt(d.high)}`;
    case 'mixture': return 'mixture of ' + d.components.length;
  }
  return d.type;
}
function hist(h) {
  const w = 206, ht = 34, svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('width', w); svg.setAttribute('height', ht); svg.setAttribute('class', 'hist');
  const c = h.counts, mx = Math.max(...c, 1), bw = w / c.length;
  c.forEach((v, i) => {
    const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    const hh = Math.max(1, (v / mx) * (ht - 2));
    r.setAttribute('x', i * bw + 0.5); r.setAttribute('y', ht - hh); r.setAttribute('width', Math.max(1, bw - 1)); r.setAttribute('height', hh);
    r.setAttribute('fill', '#c7d2fe'); svg.append(r);
  });
  return svg;
}

document.title = Q.title;
document.getElementById('title').append(Q.url ? el('a', {href: Q.url}, Q.title) : Q.title);
document.getElementById('forecast').textContent = R.final_forecast;
document.getElementById('meta').textContent =
  `${Q.type.replace('_', ' ')} question · made ${Q.today.slice(0, 10)}` +
  (R.cost_usd != null ? ` · model cost $${R.cost_usd.toFixed(2)}` : '') +
  (Q.type === 'date' ? ' · values are days after the forecast date' : '') +
  (Q.unit ? ` · unit: ${Q.unit}` : '');

// columns by depth: assumptions first, then each layer of formulas
const board = document.getElementById('board'), cards = {};
const maxLevel = Math.max(...Object.values(LEVEL));
for (let lv = 0; lv <= maxLevel; lv++) {
  const col = el('div', {class: 'col'}, el('h2', {}, lv === 0 ? 'Assumptions' : (lv === maxLevel ? 'Result' : 'Step ' + lv)));
  M.nodes.filter(n => LEVEL[n.id] === lv)
    .sort((a, b) => (SENS[b.id] || 0) - (SENS[a.id] || 0))
    .forEach(n => {
      const s = STATS[n.id];
      const cls = ['card', n.kind, outputs.has(n.id) ? 'output' : '', contested.has(n.id) ? 'contested' : ''].join(' ');
      const card = el('div', {class: cls, id: 'card-' + n.id},
        el('div', {class: 'label'}, n.label || n.id, contested.has(n.id) ? el('span', {class: 'tag'}, 'debated') : null),
        el('div', {class: 'value'}, fmtv(n, n.kind === 'input' && n.dist.type === 'bernoulli' ? s.mean : (isProb(n) ? s.mean : s.p50))),
        el('div', {class: 'range'}, `90%: ${fmtv(n, s.p5)} to ${fmtv(n, s.p95)}`),
        hist(HIST[n.id]),
        el('div', {class: 'foot'}, n.kind === 'input' ? distText(n.dist) : '= ' + n.formula));
      if (n.kind === 'input') {
        const bar = el('div', {class: 'infl', title: `influence ${(SENS[n.id] || 0).toFixed(2)}`}, el('div'));
        bar.firstChild.style.width = Math.round(100 * Math.min(1, SENS[n.id] || 0)) + '%';
        card.append(bar);
      }
      card.onclick = () => showDetail(n.id);
      cards[n.id] = card; col.append(card);
    });
  board.append(col);
}

function drawArrows() {
  const svg = document.getElementById('arrows'), b = board.getBoundingClientRect();
  svg.setAttribute('width', board.scrollWidth); svg.setAttribute('height', board.scrollHeight);
  svg.innerHTML = '<defs><marker id="ah" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#98a2b3"/></marker></defs>';
  for (const [to, froms] of Object.entries(DEPS)) for (const from of froms) {
    const a = cards[from].getBoundingClientRect(), c = cards[to].getBoundingClientRect();
    const x1 = a.right - b.left + board.scrollLeft, y1 = a.top + a.height / 2 - b.top;
    const x2 = c.left - b.left + board.scrollLeft - 2, y2 = c.top + c.height / 2 - b.top;
    const p = document.createElementNS('http://www.w3.org/2000/svg', 'path'), dx = Math.max(24, (x2 - x1) / 2);
    p.setAttribute('d', `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`);
    p.setAttribute('fill', 'none'); p.setAttribute('stroke', '#98a2b3'); p.setAttribute('stroke-width', '1.4');
    p.setAttribute('marker-end', 'url(#ah)'); svg.append(p);
  }
}
window.addEventListener('load', drawArrows); window.addEventListener('resize', drawArrows);

function showDetail(id) {
  const n = byId[id], body = document.getElementById('detail-body');
  Object.values(cards).forEach(c => c.classList.remove('selected')); cards[id].classList.add('selected');
  body.innerHTML = '';
  body.append(el('h3', {}, n.label || n.id), el('p', {class: 'meta'}, `id: ${n.id} · ${n.kind}` + (n.kind === 'input' ? ` · influence ${(SENS[n.id] || 0).toFixed(2)}` : '')));
  if (n.kind === 'formula') body.append(el('p', {}, el('b', {}, 'Formula: '), el('code', {}, n.formula)));
  else body.append(el('p', {}, el('b', {}, 'Value: '), distText(n.dist)));
  if (n.assumption) body.append(el('p', {}, el('b', {}, 'Assumption: '), n.assumption));
  if (n.evidence) body.append(el('p', {}, el('b', {}, 'Evidence: '), n.evidence));
  if ((n.past_cases || []).length) body.append(el('p', {}, el('b', {}, 'Past cases: '), n.past_cases.join('; ')));
  const rounds = [['Each model\'s value', R.values_round1], ['After debate', R.values_after_debate]];
  for (const [title, vals] of rounds) {
    if (!vals) continue;
    const rows = Object.entries(vals).filter(([, v]) => v[id]);
    if (!rows.length) continue;
    const t = el('table', {}, el('tr', {}, el('th', {}, 'Model'), el('th', {}, 'Value'), el('th', {}, 'Why')));
    rows.forEach(([name, v]) => t.append(el('tr', {}, el('td', {}, name), el('td', {}, distText(v[id].dist)), el('td', {}, v[id].why))));
    body.append(el('p', {}, el('b', {}, title)), t);
  }
  const deb = (R.contested || []).find(c => c.node === id);
  if (deb) {
    body.append(el('p', {}, el('b', {}, 'Forecast with each model\'s value: ')));
    const ul = el('ul'); Object.entries(deb.forecast_by_model).forEach(([k, v]) => ul.append(el('li', {}, `${k}: ${v}`))); body.append(ul);
  }
  document.getElementById('detail').classList.add('open');
}
function closeDetail() { document.getElementById('detail').classList.remove('open'); Object.values(cards).forEach(c => c.classList.remove('selected')); }

// sections under the board
const S = document.getElementById('sections');
function section(title, ...kids) { S.append(el('h2', {}, title), el('div', {class: 'box'}, ...kids)); }
function list(items) { const ul = el('ul'); items.forEach(i => ul.append(el('li', {}, i))); return ul; }

if (Q.type === 'multiple_choice' && R.option_probs)
  section('Option probabilities', list(Object.entries(R.option_probs).map(([o, p]) => `${o}: ${(p * 100).toFixed(1)}%`)));
section('How the forecast moved', list([
  `Draft map: ${R.draft_forecast}`,
  `After critiques and combining the three models: ${R.combined_forecast}`,
  R.debated_forecast ? `After debate: ${R.debated_forecast}` : 'No debate round: the models agreed on the influential assumptions.',
  `After calibration: ${R.final_forecast}`]));
if (Object.keys(R.debate_arguments || {}).length)
  section('Debate', ...Object.entries(R.debate_arguments).map(([k, v]) => el('p', {}, el('b', {}, k + ': '), v)));
const cal = R.calibration || {};
section('Calibration against past cases',
  cal.check && cal.check.base_rate != null ? el('p', {}, el('b', {}, 'Plain base rate: '), JSON.stringify(cal.check.base_rate), ' (', cal.check.base_rate_basis || '', ')') : el('p', {}, 'No base rate could be computed from the past cases.'),
  (cal.flags || []).length ? list(cal.flags.map(f => el('span', {class: 'flag'}, f))) : el('p', {}, 'No assumption conflicted with its past cases.'),
  (cal.responses || []).length ? list(cal.responses.map(r => `${r.action || ''}: ${r.why || ''}`)) : null);
const crit = Object.entries(R.critiques || {});
if (crit.length) section('Structure critiques', ...crit.map(([name, c]) =>
  el('div', {}, el('p', {}, el('b', {}, name + ': '), c.overall || ''), list((c.issues || []).map(i => `${i.kind}: ${i.problem} → ${i.fix}`)))),
  (R.merge_decisions || []).length ? el('p', {}, el('b', {}, 'Accepted / rejected: ')) : null,
  (R.merge_decisions || []).length ? list(R.merge_decisions.map(d => `${d.accepted ? 'accepted' : 'rejected'} ${d.issue}: ${d.why}`)) : null);
const pc = (R.past_cases || {}).cases || [];
section('Past cases (Wikipedia)', pc.length ? list(pc.map(c => `${c.name} (${c.year}): ${c.outcome} [${c.source}]`)) : el('p', {}, 'None found.'));
section('Research brief', el('details', {}, el('summary', {}, 'Show'), el('pre', {}, R.research_brief || '')));
if (R.cost_by_step) section('Cost by step', list(Object.entries(R.cost_by_step).map(([k, v]) => `${k}: $${v.toFixed(3)}`)));
</script>
</body>
</html>
"""


def _layout(m: dict) -> tuple[dict[str, list[str]], dict[str, int]]:
    deps = {
        n["id"]: sorted(formula_names(n["formula"])) if n["kind"] == "formula" else []
        for n in m["nodes"]
    }
    levels: dict[str, int] = {}

    def level(nid: str) -> int:
        if nid not in levels:
            levels[nid] = 0 if not deps[nid] else 1 + max(level(d) for d in deps[nid])
        return levels[nid]

    for nid in deps:
        level(nid)
    return {k: v for k, v in deps.items() if v}, levels


def render_html(record: dict) -> str:
    deps, levels = _layout(record["final_map"])
    data = {**record, "_deps": deps, "_levels": levels}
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
