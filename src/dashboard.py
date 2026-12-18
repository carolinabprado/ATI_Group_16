"""`python main.py dashboard`: ONE static HTML file with our predictions, opened by double-click.
Nothing runs live and nothing talks to a server: the data from the saved models is written into the file.

Step 1  export_predictions   the predictions of BOTH models for purchases the models have not learned from
        split "validation"   the hold-out (most recent rows), predicted by models fitted on the development rows only
        split "test"         test.csv, predicted by the saved final models (models/classifier.joblib, models/regressor.joblib)
        The expected spend is given only for purchases predicted to return (probability >= classification.threshold).
Step 2  export_explanations  LIME for the highest, median and mean test prediction of each model
Step 3  build_dashboard      the two CSVs (outputs/dashboard/) -> outputs/dashboard/dashboard.html

predictions CSV   split, ID, customer_id, purchase_date, proba_return, predicted_return, predicted_spend,
                  actual_return, actual_spend   (actuals are empty for test; spend is empty when not predicted to return)
explanations CSV  split, ID, model, rank, rule, weight, fidelity_r2   (model: classification | regression)
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.classification import split_features_target, time_holdout_split
from src.data import load_clean
from src.explain import lime_explanations
from src.regression import regression_rows
from src.regression import split_features_target as split_regression
from src.train_classification import prepare_rows

PRED_COLS = ["split", "ID", "customer_id", "purchase_date", "proba_return", "predicted_return",
             "predicted_spend", "actual_return", "actual_spend"]
EXPL_COLS = ["split", "ID", "model", "rank", "rule", "weight", "fidelity_r2"]
SPLITS = ["test", "validation"]          # test first: it is the one with LIME explanations
MODELS = ["classification", "regression"]

TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Repeat purchase dashboard</title>
<style>
:root{--accent:#1f5fbf;--ink:#1d2327;--mute:#5d676f;--line:#d9dee2;--bg:#fff;--soft:#f5f7f8}
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;color:var(--ink);background:var(--bg)}
main{max-width:1120px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:20px;margin:0 0 4px;font-weight:600}
h2{font-size:15px;margin:0 0 4px;font-weight:600}
.help{color:var(--mute);font-size:12.5px;margin:0 0 8px}
section{margin-top:28px;padding-top:16px;border-top:1px solid var(--line)}
#banner{background:var(--soft);border:1px solid var(--accent);color:var(--accent);padding:8px 12px;margin:12px 0;font-weight:600}
.controls{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-end;margin-top:12px}
label{display:block;font-size:12.5px;color:var(--mute);margin-bottom:3px}
select,input{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:3px;background:#fff;color:var(--ink);min-width:170px}
select:focus,input:focus,button:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.combo{position:relative}
.combo input{width:240px}
#custList{position:absolute;left:0;right:0;top:100%;z-index:5;margin:0;padding:0;list-style:none;background:#fff;border:1px solid var(--line);max-height:260px;overflow:auto;display:none}
#custList li{padding:5px 8px;cursor:pointer;display:flex;justify-content:space-between;gap:8px}
#custList li.on,#custList li:hover{background:var(--soft)}
#custList li span{color:var(--mute);font-size:12px}
#custList li.none{cursor:default;color:var(--mute)}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;color:var(--mute);font-size:12px;background:var(--soft)}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
tr.sel td{background:#eaf1fb}
tr.click{cursor:pointer}
tr.click:hover td{background:var(--soft)}
.tablewrap{overflow-x:auto;max-height:340px;overflow-y:auto;border:1px solid var(--line)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:24px}
@media(max-width:800px){.grid2{grid-template-columns:1fr}}
.kv{display:grid;grid-template-columns:max-content 1fr 1fr;border:1px solid var(--line);max-width:640px}
.kv div{padding:6px 10px;border-bottom:1px solid var(--line)}
.kv .h{background:var(--soft);font-weight:600;color:var(--mute);font-size:12px}
.kv .l{color:var(--mute)}
.kv div:nth-last-child(-n+3){border-bottom:0}
.big{font-size:18px;font-weight:600}
.accent{color:var(--accent)}
.mute{color:var(--mute)}
.empty{color:var(--mute);padding:12px 0}
svg text{font:11px system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;fill:#5d676f}
svg .bar{fill:var(--accent)}
svg .bar:hover{opacity:.75}
svg .axis{stroke:#9aa3a9;stroke-width:1;fill:none}
svg .grid{stroke:#e6e9ec;stroke-width:1}
svg .mark{stroke:var(--ink);stroke-width:1.5;stroke-dasharray:4 3}
.wbar{display:inline-block;height:8px;vertical-align:middle;margin-right:6px}
.wbar.pos{background:var(--accent)}.wbar.neg{background:#8a949b}
#explSec{display:none}
footer{margin-top:32px;color:var(--mute);font-size:12px}
</style>
</head>
<body>
<main>
<h1>Repeat purchase dashboard</h1>
<p class="help">Everything &amp; Then Some. One row is one purchase. The horizon is the <span class="hz"></span> days after that purchase, not a calendar quarter.</p>
<div id="banner" hidden>Synthetic test data. These numbers are placeholders and are not model results.</div>

<section id="selSec" style="margin-top:12px;border-top:0;padding-top:0">
  <h2>Prediction for one purchase</h2>
  <p class="help">Pick a split and a customer. The latest purchase is used unless you choose another.</p>
  <div class="controls">
    <div><label for="split">Split</label><select id="split"></select></div>
    <div class="combo"><label for="cust">Customer (type to search)</label>
      <input id="cust" type="text" autocomplete="off" role="combobox" aria-expanded="false" aria-controls="custList" placeholder="Customer ID">
      <ul id="custList" role="listbox"></ul></div>
    <div><label for="purch">Purchase</label><select id="purch" disabled></select></div>
  </div>
  <div id="result" style="margin-top:16px"></div>
  <div id="history" style="margin-top:16px"></div>
</section>

<section id="explSec">
  <h2>Local explanation (LIME)</h2>
  <p class="help">Rules and weights for the selected purchase, per model. Fidelity R2 is how well the local surrogate matches the model near this purchase.</p>
  <div id="explBody"></div>
</section>

<section>
  <h2>Top customers by expected spend</h2>
  <p class="help">Latest purchase per customer in the selected split, predicted returners only. Expected spend is for the next <span class="hz"></span> days after that customer's latest purchase, so windows differ between customers.</p>
  <div class="controls"><div><label for="topn">Rows</label>
    <select id="topn"><option>10</option><option>25</option><option>50</option></select></div></div>
  <div id="top" style="margin-top:8px"></div>
</section>

<section>
  <h2>Distributions</h2>
  <p class="help" id="distNote"></p>
  <div class="controls"><div><label for="basis">Rows included</label>
    <select id="basis"><option value="all">All purchases</option><option value="latest">Latest purchase per customer</option></select></div></div>
  <p id="distSummary" style="margin:10px 0"></p>
  <div class="grid2">
    <div><h2>Return probability</h2><p class="help">Number of purchases per probability bin. The dashed line is the decision threshold.</p><div id="h1"></div></div>
    <div><h2>Expected spend, predicted returners</h2><p class="help" id="h2note"></p><div id="h2"></div></div>
  </div>
</section>
<footer id="foot"></footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const T = D.meta.threshold, H = D.meta.horizon_days;
const NAMES = {validation:"Validation", test:"Test"};
const $ = id => document.getElementById(id);
const st = {split:null, cust:null, pid:null};
const cache = {};
const cmpNat = (a, b) => a.localeCompare(b, undefined, {numeric:true});
const cmpRow = (a, b) => a[2] < b[2] ? -1 : a[2] > b[2] ? 1 : cmpNat(a[0], b[0]);

function el(tag, attrs, text) {
  const e = document.createElement(tag);
  if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  return e;
}
const fmtEur = v => v == null ? "not available" : v.toLocaleString("en-US", {minimumFractionDigits:2, maximumFractionDigits:2}) + " EUR";
const fmtP = p => (p * 100).toFixed(1) + " %";
const fmtN = v => v.toLocaleString("en-US");
function addDays(iso, n) {
  const d = new Date(iso + "T00:00:00Z"); d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}

function prep(split) {
  if (cache[split]) return cache[split];
  const rows = D.splits[split];
  const by = new Map();
  for (const r of rows) { let a = by.get(r[1]); if (!a) by.set(r[1], a = []); a.push(r); }
  const latest = [];
  for (const a of by.values()) { a.sort(cmpRow); latest.push(a[a.length - 1]); }
  const custs = [...by.keys()].sort(cmpNat);
  const top = latest.filter(r => r[4] === 1 && r[5] != null).sort((x, y) => y[5] - x[5]);
  return cache[split] = {rows, by, latest, custs, top};
}

/* ---------- selection ---------- */
function setSplit(s) {
  st.split = s; st.cust = null; st.pid = null;
  $("cust").value = "";
  renderAll();
}
function setCust(c) {
  const P = prep(st.split);
  st.cust = c; st.pid = null;
  $("cust").value = c;
  closeList();
  renderSel(); renderTop(); renderCharts();
}
function renderAll() { renderSel(); renderTop(); renderCharts(); }

/* ---------- searchable list ---------- */
let listItems = [], listPos = -1;
function openList() {
  const q = $("cust").value.trim().toLowerCase();
  const P = prep(st.split);
  const hits = [];
  for (const c of P.custs) {
    if (c.toLowerCase().includes(q)) { hits.push(c); if (hits.length >= 50) break; }
  }
  const ul = $("custList"); ul.textContent = "";
  listItems = hits; listPos = hits.length ? 0 : -1;
  if (!hits.length) ul.appendChild(el("li", {class:"none"}, "No customer matches"));
  hits.forEach((c, i) => {
    const li = el("li", {role:"option"});
    li.appendChild(el("b", null, c));
    li.appendChild(el("span", null, P.by.get(c).length + (P.by.get(c).length === 1 ? " purchase" : " purchases")));
    if (i === 0) li.className = "on";
    li.addEventListener("mousedown", e => { e.preventDefault(); setCust(c); });
    ul.appendChild(li);
  });
  ul.style.display = "block"; $("cust").setAttribute("aria-expanded", "true");
}
function closeList() { $("custList").style.display = "none"; $("cust").setAttribute("aria-expanded", "false"); }
function moveList(d) {
  const lis = $("custList").querySelectorAll("li[role=option]");
  if (!lis.length) return;
  lis[listPos].classList.remove("on");
  listPos = (listPos + d + lis.length) % lis.length;
  lis[listPos].classList.add("on"); lis[listPos].scrollIntoView({block:"nearest"});
}

/* ---------- selected purchase ---------- */
function selectedRow() {
  if (st.cust == null) return null;
  const a = prep(st.split).by.get(st.cust);
  if (!a) return null;
  return st.pid == null ? a[a.length - 1] : a.find(r => r[0] === st.pid) || a[a.length - 1];
}
function renderSel() {
  const P = prep(st.split), sel = $("purch"), res = $("result"), hist = $("history");
  res.textContent = ""; hist.textContent = ""; sel.textContent = "";
  const row = selectedRow();
  if (!row) {
    sel.disabled = true;
    res.appendChild(el("p", {class:"empty"}, "No customer selected. Search above or click a customer in the top list."));
    renderExpl(null); return;
  }
  const a = P.by.get(st.cust);
  sel.disabled = false;
  a.slice().reverse().forEach((r, i) => sel.appendChild(el("option", {value:r[0]}, r[2] + "  (ID " + r[0] + ")" + (i === 0 ? "  latest" : ""))));
  sel.value = row[0];

  const hasActual = st.split !== "test";
  const [id, , date, p, pred, spend, aret, aspend] = row;
  const kv = el("div", {class:"kv"});
  const cell = (cls, txt, cls2) => { const d = el("div", {class:cls + (cls2 ? " " + cls2 : "")}, txt); kv.appendChild(d); return d; };
  cell("h", ""); cell("h", "Predicted"); cell("h", hasActual ? "Actual" : "");
  cell("l", "Returns within " + H + " days");
  cell("big" + (pred ? " accent" : ""), pred ? "Yes" : "No");
  cell("", hasActual ? (aret == null ? "not available" : aret ? "Yes" : "No") : "not known for test");
  cell("l", "Return probability");
  cell("", fmtP(p) + "  (threshold " + (T * 100).toFixed(0) + " %)");
  cell("", "");
  cell("l", "Spend in the " + H + " days");
  cell("", pred ? fmtEur(spend) : "not shown (predicted not to return)");
  cell("", !hasActual ? "" : aret === 1 ? fmtEur(aspend) : aret === 0 ? "none (did not return)" : "not available");
  res.appendChild(kv);
  const win = date + " to " + addDays(date, H);
  res.appendChild(el("p", {class:"help", style:"margin-top:8px"},
    "Purchase " + id + ", customer " + st.cust + ". Window: " + win + "." +
    (hasActual ? " The validation models were fitted on older purchases only, so the model did not see this purchase when predicting it."
               : " Test purchases have no actual outcome.")));

  // purchase history for this customer
  hist.appendChild(el("h2", null, "Purchases of customer " + st.cust + " in " + NAMES[st.split].toLowerCase()));
  const wrap = el("div", {class:"tablewrap"}), tb = el("table"), th = el("tr");
  const heads = ["Date", "ID", "Probability", "Return", "Expected spend (EUR)"].concat(hasActual ? ["Actual return", "Actual spend (EUR)"] : []);
  heads.forEach((h, i) => th.appendChild(el("th", i >= 2 && i !== 3 && i !== 5 ? {class:"n"} : null, h)));
  const thead = el("thead"); thead.appendChild(th); tb.appendChild(thead);
  const body = el("tbody");
  a.slice().reverse().slice(0, 200).forEach(r => {
    const tr = el("tr", {class:"click" + (r[0] === row[0] ? " sel" : "")});
    const vals = [r[2], r[0], fmtP(r[3]), r[4] ? "Yes" : "No", r[4] && r[5] != null ? r[5].toFixed(2) : "-"];
    if (hasActual) vals.push(r[6] == null ? "-" : r[6] ? "Yes" : "No", r[7] == null ? "-" : r[7].toFixed(2));
    vals.forEach((v, i) => body.appendChild(tr).appendChild(el("td", i === 2 || i === 4 || i === 6 ? {class:"n"} : null, v)));
    tr.addEventListener("click", () => { st.pid = r[0]; renderSel(); renderCharts(); });
    body.appendChild(tr);
  });
  tb.appendChild(body); wrap.appendChild(tb); hist.appendChild(wrap);
  if (a.length > 200) hist.appendChild(el("p", {class:"help"}, "Showing the latest 200 of " + a.length + " purchases."));
  renderExpl(row);
}

/* ---------- optional explanations ---------- */
function renderExpl(row) {
  const sec = $("explSec"), body = $("explBody");
  if (!D.meta.has_explanations) { sec.style.display = "none"; return; }
  sec.style.display = "block"; body.textContent = "";
  if (!row) { body.appendChild(el("p", {class:"empty"}, "Select a customer to see the explanation.")); return; }
  const rows = D.expl[st.split + "|" + row[0]] || [];
  if (!rows.length) { body.appendChild(el("p", {class:"empty"}, "No explanation was exported for this purchase.")); return; }
  const g = el("div", {class:"grid2"});
  for (const m of ["classification", "regression"]) {
    const part = el("div");
    part.appendChild(el("h2", null, m === "classification" ? "Return decision" : "Expected spend"));
    const mine = rows.filter(r => r[0] === m).sort((x, y) => x[1] - y[1]);
    if (m === "regression" && !row[4]) part.appendChild(el("p", {class:"empty"}, "Not shown: predicted not to return."));
    else if (!mine.length) part.appendChild(el("p", {class:"empty"}, "No rows for this model."));
    else {
      const r2 = mine.find(r => r[4] != null);
      if (r2) part.appendChild(el("p", {class:"help"}, "Fidelity R2: " + r2[4].toFixed(3)));
      const maxw = Math.max(...mine.map(r => Math.abs(r[3]))) || 1;
      const tb = el("table"), h = el("tr");
      ["Rank", "Rule", "Weight"].forEach(x => h.appendChild(el("th", null, x)));
      const thead = el("thead"); thead.appendChild(h); tb.appendChild(thead);
      const tbody = el("tbody");
      mine.forEach(r => {
        const tr = el("tr"); tr.appendChild(el("td", null, String(r[1]))); tr.appendChild(el("td", null, r[2]));
        const td = el("td"); const b = el("span", {class:"wbar " + (r[3] >= 0 ? "pos" : "neg"), style:"width:" + Math.max(2, Math.abs(r[3]) / maxw * 60) + "px"});
        td.appendChild(b); td.appendChild(document.createTextNode((r[3] >= 0 ? "+" : "") + r[3].toFixed(3)));
        tr.appendChild(td); tbody.appendChild(tr);
      });
      tb.appendChild(tbody); part.appendChild(tb);
    }
    g.appendChild(part);
  }
  body.appendChild(g);
}

/* ---------- top customers ---------- */
function renderTop() {
  const P = prep(st.split), box = $("top"), n = +$("topn").value;
  box.textContent = "";
  if (!P.top.length) { box.appendChild(el("p", {class:"empty"}, "No predicted returners with an expected spend in this split.")); return; }
  const tb = el("table"), h = el("tr");
  [["Rank"], ["Customer"], ["Latest purchase"], ["Window ends"], ["Probability", 1], ["Expected spend (EUR)", 1]].forEach(x => h.appendChild(el("th", x[1] ? {class:"n"} : null, x[0])));
  const thead = el("thead"); thead.appendChild(h); tb.appendChild(thead);
  const body = el("tbody");
  P.top.slice(0, n).forEach((r, i) => {
    const tr = el("tr", {class:"click" + (r[1] === st.cust ? " sel" : "")});
    [String(i + 1), r[1], r[2], addDays(r[2], H), fmtP(r[3]), r[5].toFixed(2)].forEach((v, j) => tr.appendChild(el("td", j >= 4 ? {class:"n"} : null, v)));
    tr.addEventListener("click", () => { setCust(r[1]); window.scrollTo({top:0, behavior:"smooth"}); });
    body.appendChild(tr);
  });
  tb.appendChild(body);
  const wrap = el("div", {class:"tablewrap"}); wrap.appendChild(tb); box.appendChild(wrap);
  box.appendChild(el("p", {class:"help", style:"margin-top:6px"}, "Showing " + Math.min(n, P.top.length) + " of " + fmtN(P.top.length) + " predicted returners in " + NAMES[st.split].toLowerCase() + "."));
}

/* ---------- charts ---------- */
function niceStep(max, ticks) {
  const raw = max / ticks, mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * mag;
}
function svgEl(tag, attrs, text) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  return e;
}
function histogram(box, values, o) {
  box.textContent = "";
  if (!values.length) { box.appendChild(el("p", {class:"empty"}, "No data.")); return; }
  const W = 520, Ht = 250, m = {l:46, r:22, t:10, b:44}, pw = W - m.l - m.r, ph = Ht - m.t - m.b;
  const counts = new Array(o.bins).fill(0), bw = (o.max - o.min) / o.bins;
  for (const v of values) { let i = Math.floor((v - o.min) / bw); if (i < 0) i = 0; if (i >= o.bins) i = o.bins - 1; counts[i]++; }
  const ymax = Math.max(...counts), step = niceStep(ymax, 4), ytop = Math.ceil(ymax / step) * step;
  const X = v => m.l + (v - o.min) / (o.max - o.min) * pw, Y = c => m.t + ph - c / ytop * ph;
  const s = svgEl("svg", {viewBox:"0 0 " + W + " " + Ht, width:"100%", role:"img", "aria-label":o.label});
  for (let y = 0; y <= ytop + 1e-9; y += step) {
    s.appendChild(svgEl("line", {class:"grid", x1:m.l, x2:W - m.r, y1:Y(y), y2:Y(y)}));
    s.appendChild(svgEl("text", {x:m.l - 6, y:Y(y) + 4, "text-anchor":"end"}, fmtN(y)));
  }
  counts.forEach((c, i) => {
    if (!c) return;
    const lo = o.min + i * bw, hi = lo + bw;
    const r = svgEl("rect", {class:"bar", x:X(lo) + 0.5, y:Y(c), width:Math.max(1, X(hi) - X(lo) - 1), height:m.t + ph - Y(c)});
    r.appendChild(svgEl("title", {}, o.fmt(lo) + " to " + o.fmt(hi) + (i === o.bins - 1 && o.overflow ? " and above" : "") + ": " + fmtN(c)));
    s.appendChild(r);
  });
  s.appendChild(svgEl("line", {class:"axis", x1:m.l, x2:W - m.r, y1:m.t + ph, y2:m.t + ph}));
  s.appendChild(svgEl("line", {class:"axis", x1:m.l, x2:m.l, y1:m.t, y2:m.t + ph}));
  const xs = o.xstep;
  for (let v = o.min; v <= o.max + 1e-9; v += xs) {
    s.appendChild(svgEl("text", {x:X(v), y:m.t + ph + 15, "text-anchor":"middle"}, o.fmt(v)));
  }
  s.appendChild(svgEl("text", {x:m.l + pw / 2, y:Ht - 6, "text-anchor":"middle"}, o.xlabel));
  s.appendChild(svgEl("text", {x:12, y:m.t + ph / 2, "text-anchor":"middle", transform:"rotate(-90 12 " + (m.t + ph / 2) + ")"}, "Purchases"));
  for (const mk of o.marks || []) {
    const x = X(Math.min(o.max, Math.max(o.min, mk.v)));
    s.appendChild(svgEl("line", {class:"mark", x1:x, x2:x, y1:m.t, y2:m.t + ph}));
    const t = svgEl("text", {x:x + (mk.left ? -4 : 4), y:m.t + 10 + (mk.row || 0) * 12, "text-anchor":mk.left ? "end" : "start"}, mk.text + (mk.v > o.max ? " (above axis)" : ""));
    t.style.fill = "#1d2327"; s.appendChild(t);
  }
  box.appendChild(s);
}
function pctile(sorted, q) { return sorted[Math.min(sorted.length - 1, Math.floor(q * (sorted.length - 1)))]; }
function renderCharts() {
  const P = prep(st.split), rows = $("basis").value === "latest" ? P.latest : P.rows;
  const n = rows.length, ret = rows.filter(r => r[4] === 1), dates = P.rows.map(r => r[2]).sort();
  $("distNote").textContent = NAMES[st.split] + " split: " + fmtN(P.rows.length) + " purchases, " + fmtN(P.custs.length) +
    " customers, purchase dates " + dates[0] + " to " + dates[dates.length - 1] + ".";
  $("distSummary").textContent = fmtN(n) + " purchases included. Predicted to return: " + fmtN(ret.length) + " (" + (n ? (ret.length / n * 100).toFixed(1) : "0") + " %).";
  const row = selectedRow();
  const marks1 = [{v:T, text:"threshold " + T, left:T > 0.7}];
  if (row) marks1.push({v:row[3], text:"selected " + row[3].toFixed(2), left:row[3] > 0.7, row:1});
  histogram($("h1"), rows.map(r => r[3]), {min:0, max:1, bins:20, xstep:0.1, fmt:v => v.toFixed(2), xlabel:"Return probability", label:"Histogram of return probability", marks:marks1});
  const sp = ret.map(r => r[5]).filter(v => v != null).sort((a, b) => a - b);
  let max = 1, xstep = 1, overflow = false;
  if (sp.length) {
    const cap = pctile(sp, 0.99), s = niceStep(Math.max(cap, 1e-9), 5);
    max = Math.ceil(cap / s) * s || s; xstep = max / 5; overflow = sp[sp.length - 1] > max;
    xstep = niceStep(max, 5); max = Math.ceil(max / xstep) * xstep;
  }
  $("h2note").textContent = "Purchases per expected-spend bin, EUR over " + H + " days." + (overflow ? " Values above " + fmtN(max) + " are in the last bin." : "");
  const marks2 = row && row[4] && row[5] != null ? [{v:row[5], text:"selected " + fmtN(Math.round(row[5])), left:row[5] > max * 0.7}] : [];
  histogram($("h2"), sp, {min:0, max, bins:20, xstep, overflow, fmt:v => fmtN(Math.round(v * 100) / 100), xlabel:"Expected spend (EUR)", label:"Histogram of expected spend", marks:marks2});
}

/* ---------- init ---------- */
function init() {
  document.querySelectorAll(".hz").forEach(e => e.textContent = H);
  if (D.meta.synthetic) $("banner").hidden = false;
  const names = Object.keys(D.splits);
  if (!names.length) { document.querySelector("main").appendChild(el("p", {class:"empty"}, "The predictions file has no rows.")); return; }
  names.forEach(s => $("split").appendChild(el("option", {value:s}, NAMES[s])));
  $("split").addEventListener("change", e => setSplit(e.target.value));
  $("purch").addEventListener("change", e => { st.pid = e.target.value; renderSel(); renderCharts(); });
  $("topn").addEventListener("change", renderTop);
  $("basis").addEventListener("change", renderCharts);
  const ci = $("cust");
  ci.addEventListener("input", openList);
  ci.addEventListener("focus", openList);
  ci.addEventListener("blur", closeList);
  ci.addEventListener("keydown", e => {
    if (e.key === "ArrowDown") { e.preventDefault(); moveList(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); moveList(-1); }
    else if (e.key === "Enter") { e.preventDefault(); if (listPos >= 0 && listItems[listPos]) setCust(listItems[listPos]); }
    else if (e.key === "Escape") closeList();
  });
  $("foot").textContent = "Source: " + D.meta.source + ". Decision threshold " + T + ". Generated by python main.py dashboard.";
  st.split = names[0]; $("split").value = st.split;
  renderAll();
}
init();
</script>
</body>
</html>
'''




def warn(msg):
    print("warning: " + msg, file=sys.stderr)


def fail(msg):
    sys.exit("error: " + msg)


def read_csv(path, required):
    if not os.path.isfile(path):
        fail(f"file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in required if c not in df.columns]
    if missing:
        fail(f"{os.path.basename(path)} is missing columns: {', '.join(missing)}")
    df = df[required].copy()
    for c in df.columns:
        df[c] = df[c].str.strip()
    return df


def num(series, name, allow_empty=True):
    out = pd.to_numeric(series.replace("", pd.NA), errors="coerce")
    bad = series.ne("") & out.isna()
    if bad.any():
        fail(f"column {name} has non-numeric values (first: {series[bad].iloc[0]!r})")
    if not allow_empty and out.isna().any():
        fail(f"column {name} has empty values")
    return out


def load_predictions(path, threshold):
    df = read_csv(path, PRED_COLS)
    df["split"] = df["split"].str.lower()
    unknown = sorted(set(df["split"]) - set(SPLITS))
    if unknown:
        fail(f"unknown split values: {unknown}; expected {SPLITS}")
    if (df["ID"] == "").any() or (df["customer_id"] == "").any():
        fail("ID and customer_id must not be empty")
    if df.duplicated(["split", "ID"]).any():
        fail("duplicate (split, ID) pairs in predictions")
    dates = pd.to_datetime(df["purchase_date"], errors="coerce")
    if dates.isna().any():
        fail("purchase_date has values that are not dates")
    df["purchase_date"] = dates.dt.strftime("%Y-%m-%d")
    df["p"] = num(df["proba_return"], "proba_return", allow_empty=False)
    if ((df["p"] < 0) | (df["p"] > 1)).any():
        fail("proba_return must be in [0, 1]")
    df["pred"] = num(df["predicted_return"], "predicted_return", allow_empty=False)
    if not df["pred"].isin([0, 1]).all():
        fail("predicted_return must be 0 or 1")
    df["spend"] = num(df["predicted_spend"], "predicted_spend")
    df["aret"] = num(df["actual_return"], "actual_return")
    df["aspend"] = num(df["actual_spend"], "actual_spend")
    if not df["aret"].dropna().isin([0, 1]).all():
        fail("actual_return must be 0 or 1 or empty")

    mismatch = int(((df["p"] >= threshold).astype(int) != df["pred"]).sum())
    if mismatch:
        warn(f"{mismatch} rows where predicted_return disagrees with proba_return >= {threshold}; "
             "the dashboard shows predicted_return as given")
    stray = (df["pred"] == 0) & df["spend"].notna()
    if stray.any():
        warn(f"{int(stray.sum())} rows have predicted_spend but predicted_return == 0; spend is ignored")
        df.loc[stray, "spend"] = pd.NA
    if ((df["pred"] == 1) & df["spend"].isna()).any():
        warn("some predicted returners have no predicted_spend; the dashboard shows 'not available'")
    test_actual = (df["split"] == "test") & (df["aret"].notna() | df["aspend"].notna())
    if test_actual.any():
        warn(f"{int(test_actual.sum())} test rows have actuals; they are dropped")
        df.loc[df["split"] == "test", ["aret", "aspend"]] = pd.NA
    stray = (df["aret"] == 0) & df["aspend"].notna()
    if stray.any():
        warn(f"{int(stray.sum())} rows have actual_spend but actual_return == 0; actual spend is ignored")
        df.loc[stray, "aspend"] = pd.NA
    return df


def cell(v, digits):
    return None if pd.isna(v) else round(float(v), digits)


def build_payload(pred, expl, threshold, horizon, synthetic, source):
    splits = {}
    for s in SPLITS:
        sub = pred[pred["split"] == s]
        if sub.empty:
            continue
        splits[s] = [[r.ID, r.customer_id, r.purchase_date, round(float(r.p), 6), int(r.pred),
                      cell(r.spend, 2), None if pd.isna(r.aret) else int(r.aret),
                      cell(r.aspend, 2)] for r in sub.itertuples(index=False)]
    expl_map = {}
    if expl is not None and len(expl):
        for r in expl.itertuples(index=False):
            expl_map.setdefault(f"{r.split}|{r.ID}", []).append(
                [r.model, int(r.rank), r.rule, float(r.weight), cell(r.fidelity_r2, 4)])
    return {"meta": {"threshold": threshold, "horizon_days": horizon, "synthetic": synthetic,
                     "source": source, "has_explanations": bool(expl_map)},
            "splits": splits, "expl": expl_map}


def load_explanations(path, pred):
    df = read_csv(path, EXPL_COLS)
    if df.empty:
        return None
    df["split"] = df["split"].str.lower()
    bad = ~df["model"].isin(MODELS)
    if bad.any():
        fail(f"explanations: model must be one of {MODELS}")
    df["rank"] = num(df["rank"], "rank", allow_empty=False)
    df["weight"] = num(df["weight"], "weight", allow_empty=False)
    df["fidelity_r2"] = num(df["fidelity_r2"], "fidelity_r2")
    keys = set(zip(pred["split"], pred["ID"]))
    known = [k in keys for k in zip(df["split"], df["ID"])]
    if not all(known):
        warn(f"{len(known) - sum(known)} explanation rows match no (split, ID) in predictions; dropped")
    df = df[known]
    return df.sort_values(["split", "ID", "model", "rank"])


def build_dashboard(predictions, explanations, out, threshold=0.4, horizon_days=90):
    """predictions / explanations: CSV paths (explanations may be None). Writes the HTML file `out`."""
    pred = load_predictions(predictions, threshold)
    expl = load_explanations(explanations, pred) if explanations and os.path.isfile(explanations) else None
    name = os.path.basename(predictions)
    payload = build_payload(pred, expl, threshold, horizon_days, "synthetic" in name.lower(), name)

    blob = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    blob = blob.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    html = TEMPLATE.replace("__DATA__", blob)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {out} ({len(html) / 1e6:.2f} MB, {len(pred)} purchases, "
          f"{pred['customer_id'].nunique()} customers)")


# ---------------------------------------------------------------- step 1 and 2: predictions and LIME
COLUMNS = ["split", "ID", "customer_id", "purchase_date", "proba_return", "predicted_return",
           "predicted_spend", "actual_return", "actual_spend"]


def _fit_regressor(template, rows: pd.DataFrame, config: dict):
    """A fresh copy of the tuned regressor, fitted on the returners among `rows`."""
    returners = regression_rows(rows, config)
    X, y = split_regression(returners, config)
    return clone(template).fit(X, y)


def _table(split: str, rows: pd.DataFrame, proba, spend, config: dict) -> pd.DataFrame:
    """One output block. `spend` is the regression prediction for EVERY row; it is kept only for returners."""
    d = config["data"]
    predicted = (np.asarray(proba) >= config["classification"]["threshold"]).astype(int)
    out = pd.DataFrame({"split": split, "ID": rows[d["id_column"]].to_numpy(),
                        "customer_id": rows[d["customer_column"]].to_numpy(),
                        "purchase_date": pd.to_datetime(rows[d["date_column"]]).dt.strftime("%Y-%m-%d").to_numpy(),
                        "proba_return": np.asarray(proba), "predicted_return": predicted,
                        "predicted_spend": np.where(predicted == 1, np.maximum(np.asarray(spend), 0), np.nan)})   # a spend cannot be negative
    target, spend_target = d["target_classification"], d["target_regression"]
    if target in rows.columns:                                  # not for test.csv
        out["actual_return"] = rows[target].to_numpy()
        out["actual_spend"] = np.where(rows[target].to_numpy() == 1, rows[spend_target].to_numpy(), np.nan)
    else:
        out["actual_return"] = np.nan
        out["actual_spend"] = np.nan
    return out[COLUMNS]


def export_predictions(config: dict):
    """Writes the predictions CSV. Returns (table, what the LIME step needs)."""
    d = config["data"]
    train, test, customers, _ = load_clean(config)
    train, test = prepare_rows(train, customers, config), prepare_rows(test, customers, config)
    dev, hold = time_holdout_split(train, d["date_column"], config["cv"]["holdout_fraction"])
    X_dev, y_dev = split_features_target(dev, config)
    X_hold, _ = split_features_target(hold, config)
    X_test, _ = split_features_target(test, config)

    models = config["paths"]["models"]
    classifier = joblib.load(os.path.join(models, "classifier.joblib"))
    regressor = joblib.load(os.path.join(models, "regressor.joblib"))

    # validation: the hold-out, models fitted on the development rows only
    clf_dev = clone(classifier).fit(X_dev, y_dev)
    reg_dev = _fit_regressor(regressor, dev, config)
    blocks = [_table("validation", hold, clf_dev.predict_proba(X_hold)[:, 1], reg_dev.predict(X_hold), config)]

    # test: the saved final models
    blocks.append(_table("test", test, classifier.predict_proba(X_test)[:, 1], regressor.predict(X_test), config))

    table = pd.concat(blocks, ignore_index=True)
    path = config["dashboard"]["predictions"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    table.to_csv(path, index=False)
    print(f"{len(table)} purchases -> {path}\n" + table.groupby("split").agg(
        purchases=("ID", "size"), predicted_to_return=("predicted_return", "sum")).to_string())
    X_train, _ = split_features_target(train, config)      # the background of LIME: all training purchases
    return table, (X_train, X_test, classifier, regressor)


def _pick(values: pd.Series) -> dict:
    """The highest value, the one closest to the median and the one closest to the mean (index labels)."""
    return {"highest": values.idxmax(),
            "median": (values - values.median()).abs().idxmin(),
            "mean": (values - values.mean()).abs().idxmin()}


def export_explanations(table: pd.DataFrame, extra, config: dict) -> None:
    """LIME for the highest, median and mean test prediction of each model (test rows: the models never saw them)."""
    X_background, X_test, classifier, regressor = extra
    lime_config = config["dashboard"]
    test_table = table[table["split"] == "test"].reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    seed, rules = config["seed"], config["explain"].get("lime_num_features", 5)

    picked = {"classification": _pick(test_table["proba_return"]),
              "regression": _pick(test_table["predicted_spend"].dropna())}     # only predicted returners
    pipelines = {"classification": (classifier, config["classification"]["preprocessing"]),
                 "regression": (regressor, config["regression"]["preprocessing"])}
    rows = []
    for mode, which in picked.items():
        pipeline, preprocessing = pipelines[mode]
        explanations = lime_explanations(pipeline, X_background, X_test.loc[list(which.values())], preprocessing,
                                         mode, rules, seed)
        for (name, i), e in zip(which.items(), explanations):
            for rank, (rule, weight) in enumerate(e.as_list(), start=1):
                rows.append({"split": "test", "ID": test_table.loc[i, "ID"], "model": mode, "which": name,
                             "rank": rank, "rule": rule, "weight": weight, "fidelity_r2": e.score})
    out = pd.DataFrame(rows)
    path = lime_config["explanations"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    out.to_csv(path, index=False)
    print(f"LIME: {out[['model', 'ID']].drop_duplicates().shape[0]} explanations -> {path}")


def run_dashboard(config: dict) -> None:
    """The whole `python main.py dashboard` command (needs both trained models)."""
    table, extra = export_predictions(config)
    export_explanations(table, extra, config)
    d = config["dashboard"]
    build_dashboard(d["predictions"], d["explanations"], d["html"], config["classification"]["threshold"])
