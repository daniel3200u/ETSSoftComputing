import ast
import heapq
import io
import math
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Footwear Warehouse Order Picking Route Generator",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_DIR = (
    Path(__file__).resolve().parent
    / "Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company"
)

GITHUB_BASE = (
    "https://raw.githubusercontent.com/daniel3200u/ETSSoftComputing/refs/heads/main/"
    "Order%20Picking%20Dataset%20from%20a%20Warehouse%20of%20a%20Footwear%20Manufacturing%20Company"
)

HOST_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;700&display=swap" rel="stylesheet">
<style>
html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: #ffffff;
    color: #000000;
    font-family: Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
.block-container {
    padding-top: 1rem;
    padding-bottom: 2.5rem;
    max-width: 1460px;
}
[data-testid="stSidebar"] {
    background-color: #f4f6f6;
    border-right: 1px solid #d5dada;
}
</style>
"""

COMPONENT_HTML = """
<div class="app-shell">
  <section class="view on" id="v-main">
    <div class="main">
      <h1>Footwear Manufacturing Warehouse<br>Order Picking Route Generator</h1>
      <p class="lbl">Masukkan storage yang harus dikunjungi</p>
      <div class="row">
        <div class="fields">
          <input id="f1" placeholder="A-R" maxlength="1" autocomplete="off" aria-label="Huruf storage">
          <i class="dash"></i>
          <input id="f2" placeholder="01-24" maxlength="2" inputmode="numeric" autocomplete="off" aria-label="Nomor lorong">
          <i class="dash"></i>
          <input id="f3" placeholder="11-13" maxlength="2" inputmode="numeric" autocomplete="off" aria-label="Level">
        </div>
        <button class="btn green" id="add" type="button">Tambahkan</button>
      </div>
      <div class="row row-sp">
        <button class="btn blue" id="lay" type="button">
          Pilih lewat layout
          <span class="grid4"><i></i><i></i><i></i><i></i></span>
        </button>
      </div>
      <div id="msg" role="status"></div>
      <div id="selwrap" style="display:none">
        <p class="lbl lbl-sel" id="sellbl">Storage yang harus dikunjungi:</p>
        <div class="sel"><div class="chips" id="chips"></div></div>
        <button class="btn green" id="gen" type="button">Generate rute</button>
      </div>
    </div>
  </section>

  <section class="view" id="v-lay">
    <div class="top">
      <button class="back" id="lb" type="button" aria-label="Kembali"></button>
      <div class="ttl">Klik untuk pilih storage</div>
      <button class="btn green ok" id="lok" type="button">
        OK
        <svg viewBox="0 0 10 16"><path d="M2 2l6 6-6 6" fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>
      </button>
    </div>
    <div class="cnt" id="lcnt"></div>
    <div class="stagewrap"><div class="stage" id="lstage"></div></div>
  </section>

  <section class="view" id="v-res">
    <div class="top">
      <button class="back" id="rb" type="button" aria-label="Kembali"></button>
      <div class="tabs" id="tabs"></div>
      <span class="spacer"></span>
    </div>
    <div class="stagewrap"><div class="stage" id="rstage"></div></div>
    <div class="chartwrap" id="chart"></div>
  </section>

  <div id="ov">
    <div class="box">
      <div id="ovt">Menghitung rute…</div>
      <div class="bar"><i id="ovb"></i></div>
    </div>
  </div>
</div>
"""

COMPONENT_CSS = """
:host {
  --bg: #fff;
  --fg: #000;
  --panel: #e9eded;
  --bd: #000;
  --block: #ced4d9;
  --card: #ced4d8;
  --dash: #8a9096;
  --grid: #c9ced2;
  --ph: .3;
  --green: #1d9762;
  --blue: #0062ff;
  --red: #f20f40;
  display: block;
  color-scheme: light;
}
* {
  box-sizing: border-box;
}
.app-shell {
  container-type: inline-size;
  background: var(--bg);
  color: var(--fg);
  font-family: Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  width: 100%;
}
.view {
  display: none;
}
.view.on {
  display: block;
}
h1 {
  font-weight: 700;
  text-transform: uppercase;
  text-align: center;
  font-size: clamp(22px, 3.8cqw, 54px);
  line-height: 1.2;
  margin: 0;
  padding: clamp(12px, 2.5cqw, 36px) 12px 0;
}
.main {
  text-align: center;
  padding-bottom: 36px;
}
.lbl {
  font-weight: 500;
  font-size: clamp(17px, 2.7cqw, 38px);
  margin: clamp(24px, 4.5cqw, 64px) 12px clamp(12px, 1.8cqw, 26px);
}
.lbl-sel {
  margin-top: clamp(12px, 2.2cqw, 32px);
}
.row {
  display: flex;
  flex-wrap: wrap;
  gap: clamp(10px, 1.5cqw, 22px) clamp(14px, 2.8cqw, 40px);
  align-items: center;
  justify-content: center;
  padding: 0 12px;
}
.row-sp {
  margin-top: clamp(10px, 1.5cqw, 22px);
}
.fields {
  display: flex;
  align-items: center;
  gap: clamp(6px, 1cqw, 15px);
}
.fields input {
  background: var(--panel);
  color: var(--fg);
  border: 1px solid var(--bd);
  border-radius: 10px;
  font: 400 clamp(16px, 2.6cqw, 36px) Inter, system-ui, sans-serif;
  text-align: center;
  padding: clamp(5px, .8cqw, 12px) clamp(6px, 1cqw, 16px);
  outline: none;
}
.fields input::placeholder {
  color: var(--fg);
  opacity: var(--ph);
}
.fields input:focus {
  box-shadow: 0 0 0 3px rgba(0, 98, 255, .35);
}
#f1 {
  width: clamp(58px, 6.8cqw, 96px);
}
#f2 {
  width: clamp(80px, 9.2cqw, 130px);
}
#f3 {
  width: clamp(80px, 8.8cqw, 124px);
}
.dash {
  width: clamp(8px, 1cqw, 16px);
  height: 2px;
  background: var(--fg);
}
.btn {
  border: 0;
  border-radius: 10px;
  color: #fff;
  font: 500 clamp(16px, 2.6cqw, 36px) Inter, system-ui, sans-serif;
  padding: clamp(5px, .8cqw, 12px) clamp(12px, 1.4cqw, 20px);
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: clamp(10px, 1.6cqw, 22px);
}
.btn:hover {
  filter: brightness(1.08);
}
.btn:active {
  transform: translateY(1px);
}
.green {
  background: var(--green);
}
.blue {
  background: var(--blue);
}
.grid4 {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: clamp(3px, .25cqw, 4px);
  width: clamp(20px, 3.2cqw, 44px);
}
.grid4 i {
  display: block;
  aspect-ratio: 1;
  background: #fff;
  border-radius: 3px;
}
#msg {
  min-height: 1.6em;
  margin: 12px 12px 0;
  color: #d6204a;
  font-size: clamp(13px, 1.35cqw, 18px);
}
.sel {
  margin: clamp(10px, 1.8cqw, 24px) clamp(8px, 1.4cqw, 20px) 0;
}
.chips {
  background: var(--panel);
  border: 1px solid var(--bd);
  border-radius: 20px;
  padding: clamp(10px, 1.4cqw, 20px);
  display: flex;
  flex-wrap: wrap;
  gap: clamp(6px, .8cqw, 11px);
  text-align: left;
  max-height: 46vh;
  overflow: auto;
}
.chip {
  background: var(--bg);
  border: 1px solid var(--bd);
  border-radius: 72px;
  display: flex;
  align-items: center;
  gap: clamp(10px, 1.5cqw, 22px);
  padding: clamp(4px, .7cqw, 10px) clamp(14px, 2cqw, 28px);
  font-size: clamp(15px, 2.4cqw, 34px);
}
.chip button {
  all: unset;
  cursor: pointer;
  width: clamp(13px, 1.7cqw, 24px);
  height: clamp(13px, 1.7cqw, 24px);
  position: relative;
}
.chip button::before,
.chip button::after {
  content: "";
  position: absolute;
  left: 0;
  right: 0;
  top: 50%;
  height: 3px;
  border-radius: 2px;
  background: var(--fg);
  transform: rotate(45deg);
}
.chip button::after {
  transform: rotate(-45deg);
}
.allx {
  font-weight: 500;
  font-size: clamp(17px, 2.6cqw, 36px);
}
.allx a,
.clr-link {
  font-size: .42em;
  font-weight: 400;
  opacity: .6;
  cursor: pointer;
  margin-left: .8em;
  text-decoration: underline;
  color: var(--fg);
}
#gen {
  margin-top: clamp(16px, 2.2cqw, 32px);
}
.top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: clamp(10px, 2cqw, 28px) clamp(10px, 4cqw, 64px) 8px;
  gap: 12px;
  position: relative;
}
.back {
  all: unset;
  cursor: pointer;
  width: clamp(34px, 3.3cqw, 48px);
  height: clamp(34px, 3.3cqw, 48px);
  flex: none;
}
.back svg {
  width: 100%;
  height: 100%;
  display: block;
}
.spacer {
  width: clamp(34px, 3.3cqw, 48px);
  flex: none;
}
.ttl {
  font-weight: 500;
  font-size: clamp(18px, 2.7cqw, 38px);
  text-align: center;
  flex: 1;
}
.ok {
  padding: clamp(4px, .6cqw, 9px) clamp(10px, 1.2cqw, 18px);
}
.ok svg {
  width: .7em;
  height: .7em;
}
.cnt {
  font-size: clamp(12px, 1.1cqw, 15px);
  text-align: center;
  opacity: .65;
  margin-bottom: 4px;
}
.tabs {
  display: flex;
  background: #000;
  border-radius: 999px;
  padding: clamp(3px, .4cqw, 6px);
  gap: clamp(2px, .4cqw, 6px);
  flex-wrap: wrap;
  justify-content: center;
}
.tab {
  all: unset;
  cursor: pointer;
  color: #fff;
  font: 500 clamp(14px, 1.9cqw, 26px) Inter, system-ui, sans-serif;
  padding: clamp(3px, .5cqw, 8px) clamp(10px, 1.4cqw, 20px);
  border-radius: 999px;
}
.tab.on {
  background: #fff;
  color: #000;
}
.stagewrap {
  overflow-x: auto;
  padding: 0 clamp(4px, 1cqw, 14px);
}
.stage {
  position: relative;
  container-type: inline-size;
  width: 100%;
  min-width: 760px;
  max-width: 1400px;
  margin: 0 auto;
}
.stage svg {
  display: block;
  width: 100%;
  height: auto;
}
.stage svg text {
  font-family: Inter, system-ui, sans-serif;
  pointer-events: none;
  user-select: none;
}
.sb {
  cursor: pointer;
}
.sb:hover {
  stroke: var(--fg);
  stroke-width: 1;
}
.info {
  position: absolute;
  left: 58%;
  right: 2%;
  bottom: 3%;
  top: 68%;
  background: var(--card);
  border-radius: 12px;
  padding: 1.2cqw 1.4cqw;
  overflow: auto;
  font-weight: 500;
  font-size: clamp(11px, 1.5cqw, 19px);
}
.info p {
  margin: 0 0 .45em;
}
.ic {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.ic span {
  background: var(--bg);
  border: .75px solid var(--bd);
  border-radius: 39px;
  display: flex;
  align-items: center;
  gap: 4px;
  padding: 0 5px 0 3px;
  font-size: 1em;
  white-space: nowrap;
}
.ic b {
  background: var(--blue);
  color: #fff;
  border-radius: 50%;
  min-width: 1.15em;
  height: 1.15em;
  font-size: .85em;
  font-weight: 500;
  display: grid;
  place-items: center;
  padding: 0 2px;
}
.chartwrap {
  max-width: 1146px;
  margin: clamp(18px, 2.8cqw, 36px) auto 24px;
  padding: 0 12px;
}
.chartwrap h2 {
  font-weight: 500;
  font-size: clamp(18px, 2.6cqw, 36px);
  text-align: center;
  margin: 0 0 12px;
}
.chartwrap svg {
  width: 100%;
  height: auto;
  display: block;
}
.chartwrap text {
  font-family: Inter, system-ui, sans-serif;
  fill: var(--fg);
}
#ov {
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, .55);
  display: none;
  place-items: center;
  z-index: 9999;
}
#ov.on {
  display: grid;
}
.box {
  background: var(--bg);
  border-radius: 16px;
  padding: 28px 32px;
  width: min(92vw, 420px);
  text-align: center;
}
#ovt {
  font-weight: 500;
  font-size: 18px;
}
.bar {
  height: 10px;
  background: var(--panel);
  border-radius: 9px;
  overflow: hidden;
  margin-top: 14px;
}
.bar i {
  display: block;
  height: 100%;
  width: 100%;
  background: linear-gradient(90deg, var(--green) 0%, #34c785 50%, var(--green) 100%);
  background-size: 200% 100%;
  animation: pulsebar 1.2s linear infinite;
}
@keyframes pulsebar {
  0% { background-position: 200% 0; }
  100% { background-position: 0 0; }
}
"""

COMPONENT_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  if (!data) return;

  const $ = (s) => parentElement.querySelector(s);
  const $$ = (s) => parentElement.querySelectorAll(s);

  const STORAGE_RAW = data.storages || [];
  const NAV_RAW = data.navs || [];
  const DEPOT = data.depot || [403, 631, "CC-08"];
  const RESULT = data.result || null;

  const SN = {};
  const ALL = [];
  for (const [n, x, y] of STORAGE_RAW) {
    SN[n] = [x, y];
    ALL.push(n);
  }

  const NAV = {};
  const LABELS = [];
  for (const [l, x, y] of NAV_RAW) {
    NAV[l] = [x, y];
    LABELS.push(l);
  }

  const fmt = (n) => {
    const parts = n.split("-");
    if (parts.length !== 3) return n;
    return parts[0] + "-" + (+parts[1]) + "-" + parts[2];
  };

  const BACK = '<svg viewBox="0 0 48 48"><circle cx="24" cy="24" r="24" fill="#000" stroke="#777" stroke-width=".5"/><path d="M28 12l-12 12 12 12" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  $("#lb").innerHTML = BACK;
  $("#rb").innerHTML = BACK;

  const KX = 1.87, KY = 0.575, PX = 62, PY = 34, W = 1280, H = 940;
  const X = (x) => PX + (x - 66) * KX;
  const Y = (y) => PY + (1471 - y) * KY;
  const BW = 27, BH = 17.4;
  const rectOf = (x, y) => `x="${(X(x) - BW / 2).toFixed(1)}" y="${(Y(y) - BH / 2).toFixed(1)}" width="${BW}" height="${BH}" rx="2"`;
  const depotEl = () => `<rect x="${(X(DEPOT[0]) - 9).toFixed(1)}" y="${(Y(DEPOT[1]) - 9).toFixed(1)}" width="18" height="18" rx="2" fill="var(--green)"/>`;

  const buildBaseSVG = () => {
    let s = "";
    const ys = [...new Set(LABELS.map((l) => NAV[l][1]))];
    ys.forEach((y) => {
      const x2 = LABELS.some((l) => l.startsWith("RC") && NAV[l][1] === y) ? 686 : 403;
      s += `<line x1="${X(66)}" x2="${X(x2)}" y1="${Y(y)}" y2="${Y(y)}" stroke="var(--dash)" stroke-dasharray="5 3"/>`;
    });
    [["LC", 66], ["CC", 403], ["RC", 686]].forEach(([g, x]) => {
      const ls = LABELS.filter((l) => l.startsWith(g)).map((l) => NAV[l][1]);
      if (ls.length > 1) {
        s += `<line x1="${X(x)}" x2="${X(x)}" y1="${Y(Math.max(...ls))}" y2="${Y(Math.min(...ls))}" stroke="var(--dash)" stroke-dasharray="5 3"/>`;
      }
    });
    LABELS.forEach((l) => {
      const [x, y] = NAV[l];
      const g = l.slice(0, 2);
      s += `<circle cx="${X(x)}" cy="${Y(y)}" r="2.6" fill="var(--dash)"/><text x="${X(x) + (g === "LC" ? -7 : 7)}" y="${Y(y) - 3}" font-size="7" text-anchor="${g === "LC" ? "end" : "start"}" fill="var(--dash)">${l}</text>`;
    });
    return s;
  };
  const BASE = buildBaseSVG();

  if (!parentElement.__ui) {
    parentElement.__ui = {
      syncVersion: -1,
      resultVersion: -1,
      view: "main",
      all: false,
      list: [],
      activeTab: "awal",
      tmpOrder: [],
      tmpSet: new Set(),
    };
  }
  const ui = parentElement.__ui;

  if (data.syncVersion !== ui.syncVersion) {
    ui.syncVersion = data.syncVersion;
    ui.all = Boolean(data.selectedAll);
    ui.list = Array.isArray(data.selectedList) ? data.selectedList.slice() : [];
    ui.view = data.view || "main";
  }
  if (RESULT && data.resultVersion !== ui.resultVersion) {
    ui.resultVersion = data.resultVersion;
    ui.activeTab = "awal";
  }

  $("#ov").classList.remove("on");

  const show = (id) => {
    $$(".view").forEach((v) => v.classList.toggle("on", v.id === id));
    ui.view = id.replace("v-", "");
  };

  const say = (t) => {
    $("#msg").textContent = t || "";
  };

  const emitAction = (payload) => {
    setTriggerValue("action", { ...payload, nonce: Date.now() + "-" + Math.random() });
  };

  const renderMain = () => {
    const has = ui.all || ui.list.length > 0;
    $("#selwrap").style.display = has ? "block" : "none";
    if (!has) return;
    if (ui.all) {
      $("#sellbl").innerHTML = '<span class="allx">Storage yang harus dikunjungi: All storage <a id="rst">reset</a></span>';
      $(".sel").style.display = "none";
      $("#rst").onclick = () => {
        ui.all = false;
        ui.list = [];
        renderMain();
        emitAction({ type: "sync", all: false, list: [] });
      };
    } else {
      $("#sellbl").innerHTML = 'Storage yang harus dikunjungi: <a class="clr-link" id="clr">hapus semua</a>';
      $(".sel").style.display = "block";
      $("#chips").innerHTML = ui.list
        .map((n, i) => `<div class="chip">${fmt(n)}<button type="button" data-i="${i}" aria-label="Hapus ${fmt(n)}"></button></div>`)
        .join("");
      $("#clr").onclick = () => {
        ui.all = false;
        ui.list = [];
        say("");
        renderMain();
        emitAction({ type: "sync", all: false, list: [] });
      };
    }
  };

  $("#chips").onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    ui.list.splice(+b.dataset.i, 1);
    renderMain();
    emitAction({ type: "sync", all: false, list: ui.list.slice() });
  };

  const resolveInputLocation = (letter, aisleNum, levelRaw) => {
    const aisleStr = String(aisleNum).padStart(2, "0");
    if (levelRaw !== "") {
      if (!/^1[1-3]$/.test(levelRaw)) return null;
      const exact = `${letter}-${aisleStr}-${levelRaw}`;
      return SN[exact] ? exact : "";
    }
    for (const lvl of ["12", "11", "13"]) {
      const candidate = `${letter}-${aisleStr}-${lvl}`;
      if (SN[candidate]) return candidate;
    }
    return "";
  };

  const addManual = () => {
    const l = $("#f1").value.trim().toUpperCase();
    if (l === "*") {
      ui.all = true;
      ui.list = [];
      ["f1", "f2", "f3"].forEach((id) => { $("#" + id).value = ""; });
      say("");
      renderMain();
      emitAction({ type: "sync", all: true, list: [] });
      return;
    }
    const a = parseInt($("#f2").value, 10);
    const c = $("#f3").value.trim();
    if (!/^[A-R]$/.test(l) || !(a >= 1 && a <= 24) || (c !== "" && !/^1[1-3]$/.test(c))) {
      say("Format tidak valid. Gunakan huruf A–R, lorong 01–24, dan level 11–13 (atau kosongkan level untuk blok rak).");
      return;
    }
    const name = resolveInputLocation(l, a, c);
    if (!name) {
      const disp = c ? `${l}-${a}-${c}` : `${l}-${a}`;
      say("Storage " + disp + " tidak ada di lantai 1.");
      return;
    }
    if (ui.all) {
      ui.all = false;
      ui.list = [];
    }
    if (ui.list.includes(name)) {
      say("Storage " + fmt(name) + " sudah ditambahkan.");
      return;
    }
    ui.list.push(name);
    say("");
    ["f1", "f2", "f3"].forEach((id) => { $("#" + id).value = ""; });
    $("#f1").focus();
    renderMain();
    emitAction({ type: "sync", all: false, list: ui.list.slice() });
  };

  $("#add").onclick = addManual;
  ["f1", "f2", "f3"].forEach((id) => {
    $("#" + id).onkeydown = (e) => {
      if (e.key === "Enter") addManual();
    };
  });

  const updateLayoutCount = () => {
    $("#lcnt").textContent = ui.tmpSet.size + " storage dipilih";
  };

  const renderLayoutSVG = () => {
    let s = `<svg viewBox="0 0 ${W} ${H}">${BASE}`;
    STORAGE_RAW.forEach(([n, x, y]) => {
      const picked = ui.tmpSet.has(n);
      s += `<g class="sb" data-n="${n}"><rect ${rectOf(x, y)} fill="${picked ? "var(--red)" : "var(--block)"}"/><text x="${X(x)}" y="${Y(y) + 2.3}" font-size="6.5" text-anchor="middle" fill="${picked ? "#000" : "var(--fg)"}">${fmt(n)}</text></g>`;
    });
    s += depotEl() + "</svg>";
    $("#lstage").innerHTML = s;
    updateLayoutCount();
  };

  const openLayout = () => {
    ui.tmpOrder = ui.all ? ALL.slice() : ui.list.slice();
    ui.tmpSet = new Set(ui.tmpOrder);
    renderLayoutSVG();
    show("v-lay");
  };

  $("#lstage").onclick = (e) => {
    const g = e.target.closest(".sb");
    if (!g) return;
    const n = g.dataset.n;
    if (ui.tmpSet.has(n)) {
      ui.tmpSet.delete(n);
      ui.tmpOrder = ui.tmpOrder.filter((k) => k !== n);
    } else {
      ui.tmpSet.add(n);
      ui.tmpOrder.push(n);
    }
    const picked = ui.tmpSet.has(n);
    g.firstChild.setAttribute("fill", picked ? "var(--red)" : "var(--block)");
    g.lastChild.setAttribute("fill", picked ? "#000" : "var(--fg)");
    updateLayoutCount();
  };

  $("#lay").onclick = openLayout;
  $("#lb").onclick = () => show("v-main");
  $("#lok").onclick = () => {
    if (ui.tmpOrder.length === ALL.length) {
      ui.all = true;
      ui.list = [];
    } else {
      ui.all = false;
      ui.list = ui.tmpOrder.slice();
    }
    say("");
    renderMain();
    show("v-main");
    emitAction({ type: "sync", all: ui.all, list: ui.list.slice() });
  };

  $("#gen").onclick = () => {
    $("#ovt").textContent = "Menghitung rute (NN, GA, SA, ACO)…";
    $("#ov").classList.add("on");
    emitAction({ type: "generate", all: ui.all, list: ui.list.slice() });
  };

  $("#rb").onclick = () => {
    show("v-main");
    emitAction({ type: "back" });
  };

  const ALGS = [["awal", "Rute Awal"], ["nn", "NN"], ["ga", "GA"], ["sa", "SA"], ["aco", "ACO"]];
  const FULL = { ga: "Genetic Algorithm", sa: "Simulated Annealing", aco: "Ant Colony Optimization" };
  const XL = { ga: "Generasi", sa: "Langkah Pendinginan", aco: "Iterasi" };
  const COL = { ga: "#1f77b4", sa: "#2ca02c", aco: "#ff7f0e" };

  const niceTicks = (lo, hi, n) => {
    const span = hi - lo || 1;
    const raw = span / n;
    const p = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / p;
    const st = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
    const ticks = [];
    for (let v = Math.ceil(lo / st) * st; v <= hi + 1e-9; v += st) {
      ticks.push(+v.toFixed(6));
    }
    return ticks;
  };

  const buildChart = (k, R) => {
    const hs = R.hist || [];
    if (!hs.length) return "";
    const w = 1146, h = 760, L = 130, Rr = w - 30, T = 20, B = h - 80, n = hs.length;
    let lo = Math.min(...hs), hi = Math.max(...hs);
    if (hi === lo) { hi += 1; lo -= 1; }
    const pad = (hi - lo) * 0.05;
    lo -= pad;
    hi += pad;
    const x0 = 1 - (n - 1) * 0.05;
    const x1 = n + (n - 1) * 0.05 || 2;
    const sx = (v) => L + ((v - x0) / (x1 - x0)) * (Rr - L);
    const sy = (v) => B - ((v - lo) / (hi - lo)) * (B - T);

    let s = `<svg viewBox="0 0 ${w} ${h}"><rect x="${L}" y="${T}" width="${Rr - L}" height="${B - T}" fill="none" stroke="var(--fg)"/>`;
    niceTicks(lo, hi, 6).forEach((v) => {
      s += `<line x1="${L}" x2="${Rr}" y1="${sy(v)}" y2="${sy(v)}" stroke="var(--grid)" stroke-dasharray="6 4"/><text x="${L - 10}" y="${sy(v) + 6}" text-anchor="end" font-size="22">${v}</text>`;
    });
    niceTicks(x0, x1, 7).forEach((v) => {
      s += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${B}" stroke="var(--grid)" stroke-dasharray="6 4"/><text x="${sx(v)}" y="${B + 30}" text-anchor="middle" font-size="22">${v}</text>`;
    });
    const pts = hs.map((v, i) => sx(i + 1).toFixed(1) + "," + sy(v).toFixed(1)).join(" ");
    s += `<polyline fill="none" stroke="${COL[k]}" stroke-width="3" points="${pts}"/>`;
    s += `<line x1="${L}" x2="${Rr}" y1="${sy(R.dist)}" y2="${sy(R.dist)}" stroke="#d62728" stroke-width="2.5" stroke-dasharray="9 6"/>`;
    const lx = Rr - 300, ly = T + 14;
    s += `<rect x="${lx}" y="${ly}" width="285" height="76" rx="6" fill="var(--bg)" stroke="var(--grid)"/>`;
    s += `<line x1="${lx + 14}" x2="${lx + 58}" y1="${ly + 24}" y2="${ly + 24}" stroke="${COL[k]}" stroke-width="3.5"/><text x="${lx + 72}" y="${ly + 31}" font-size="21">Best Distance</text>`;
    s += `<line x1="${lx + 14}" x2="${lx + 58}" y1="${ly + 54}" y2="${ly + 54}" stroke="#d62728" stroke-width="3" stroke-dasharray="9 6"/><text x="${lx + 72}" y="${ly + 61}" font-size="21">Min: ${R.dist.toFixed(2)} m</text>`;
    s += `<text x="${(L + Rr) / 2}" y="${h - 18}" text-anchor="middle" font-size="26">${XL[k]}</text>`;
    s += `<text transform="translate(34 ${(T + B) / 2}) rotate(-90)" text-anchor="middle" font-size="26">Total Jarak (meter)</text></svg>`;
    return `<h2>Grafik Konvergensi ${FULL[k]}</h2>` + s;
  };

  const buildRouteSVGPath = (segments) => {
    let d = "", arr = "";
    for (const seg of segments || []) {
      if (!seg.length) continue;
      const q = seg.map(([x, y]) => [X(x), Y(y)]);
      d += "M" + q.map((a) => a[0].toFixed(1) + "," + a[1].toFixed(1)).join("L");
      for (let j = 0; j < q.length - 1; j++) {
        const dx = q[j + 1][0] - q[j][0];
        const dy = q[j + 1][1] - q[j][1];
        const L = Math.hypot(dx, dy);
        if (L > 34) {
          const ux = dx / L, uy = dy / L;
          const mx = (q[j][0] + q[j + 1][0]) / 2;
          const my = (q[j][1] + q[j + 1][1]) / 2;
          arr += `M${(mx + ux * 5).toFixed(1)},${(my + uy * 5).toFixed(1)}L${(mx - ux * 3 - uy * 4).toFixed(1)},${(my - uy * 3 + ux * 4).toFixed(1)}L${(mx - ux * 3 + uy * 4).toFixed(1)},${(my - uy * 3 - ux * 4).toFixed(1)}Z`;
        }
      }
    }
    return { d, arr };
  };

  const showTab = (k) => {
    if (!RESULT || !RESULT.routes || !RESULT.routes[k]) return;
    ui.activeTab = k;
    $$(".tab").forEach((b) => b.classList.toggle("on", b.dataset.k === k));
    const R = RESULT.routes[k];
    const names = RESULT.names || [];
    const { d, arr } = buildRouteSVGPath(R.segments);

    const vis = {};
    R.route.forEach((id, i) => { vis[names[id]] = i + 1; });

    let s = `<svg viewBox="0 0 ${W} ${H}">${BASE}`;
    STORAGE_RAW.forEach(([n, x, y]) => {
      if (!vis[n]) {
        s += `<rect ${rectOf(x, y)} fill="var(--block)"/><text x="${X(x)}" y="${Y(y) + 2.3}" font-size="6.5" text-anchor="middle" fill="var(--fg)">${fmt(n)}</text>`;
      }
    });
    s += `<path d="${d}" fill="none" stroke="#0062ff" stroke-width="3" stroke-linejoin="round" opacity=".92"/><path d="${arr}" fill="#fff" stroke="#0062ff" stroke-width=".8"/>`;
    STORAGE_RAW.forEach(([n, x, y]) => {
      if (vis[n]) {
        const bx = X(x) - BW / 2;
        const by = Y(y) - BH / 2;
        s += `<rect ${rectOf(x, y)} fill="var(--block)"/><text x="${X(x)}" y="${by + 6.4}" font-size="6.5" font-weight="500" text-anchor="middle" fill="var(--red)">${fmt(n)}</text><rect x="${bx.toFixed(1)}" y="${(by + 8.2).toFixed(1)}" width="${BW}" height="9.2" rx="2" fill="var(--red)"/><text x="${X(x)}" y="${(by + 15.2).toFixed(1)}" font-size="${String(vis[n]).length > 2 ? 5.5 : 7.5}" font-weight="700" text-anchor="middle" fill="#fff">${vis[n]}</text>`;
      }
    });
    s += depotEl() + "</svg>";

    const awalDist = RESULT.routes.awal.dist;
    const svPct = awalDist > 0 ? ((awalDist - R.dist) / awalDist) * 100 : 0;
    const sv = k === "awal" ? "" : `<p>Penghematan dari rute awal: ${svPct.toFixed(2)}%</p>`;
    const chipsHtml = R.route.map((id, i) => `<span><b>${i + 1}</b>${fmt(names[id])}</span>`).join("");
    s += `<div class="info"><p>Total jarak: ${R.dist.toFixed(2)} m</p>${sv}<p>Urutan kunjungan:</p><div class="ic">${chipsHtml}</div></div>`;

    $("#rstage").innerHTML = s;
    $("#chart").innerHTML = buildChart(k, R);
  };

  $("#tabs").innerHTML = ALGS.map(([k, t]) => `<button class="tab" type="button" data-k="${k}">${t}</button>`).join("");
  $("#tabs").onclick = (e) => {
    const b = e.target.closest(".tab");
    if (b) showTab(b.dataset.k);
  };

  renderMain();
  if (ui.view === "lay") {
    renderLayoutSVG();
    show("v-lay");
  } else if (ui.view === "res" && RESULT) {
    showTab(ui.activeTab);
    show("v-res");
  } else {
    show("v-main");
  }
}
"""

WAREHOUSE_UI = st.components.v2.component(
    "warehouse_route_ui",
    html=COMPONENT_HTML,
    css=COMPONENT_CSS,
    js=COMPONENT_JS,
    isolate_styles=True,
)


@dataclass(frozen=True)
class WarehouseContext:
    df_storage: pd.DataFrame
    df_wave: pd.DataFrame
    df_support: pd.DataFrame
    nav: dict
    labels: list
    idx: dict
    xs: dict
    adj: list
    d_matrix: np.ndarray
    aisle_y: list
    nav_at: dict
    storages_raw: list
    navs_raw: list


@dataclass(frozen=True)
class GAParams:
    generasi_maks: int = 150
    ukuran_populasi: int = 50
    laju_mutasi: float = 0.1
    ukuran_turnamen: int = 3


@dataclass(frozen=True)
class SAParams:
    suhu_awal: float = 1000.0
    suhu_akhir: float = 1e-3
    laju_pendinginan: float = 0.98
    iterasi_per_suhu: int = 20


@dataclass(frozen=True)
class ACOParams:
    jumlah_semut: int = 30
    iterasi_maks: int = 100
    alpha: float = 1.0
    beta: float = 2.0
    rho: float = 0.5
    q: float = 100.0


@dataclass(frozen=True)
class RouteResult:
    key: str
    short_label: str
    nama: str
    rute: list
    jarak: float
    riwayat: list | None = None


def parse_point(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"Invalid support point coordinate: {value!r}")
    return pd.Series(value, index=["X", "Y", "Z"])


def build_graph(labels, nav, idx):
    adj = [[] for _ in range(len(labels))]

    def add_edge(a, b):
        distance = abs(nav[a][0] - nav[b][0]) + abs(nav[a][1] - nav[b][1])
        adj[idx[a]].append((idx[b], distance))
        adj[idx[b]].append((idx[a], distance))

    for group in ("LC", "CC", "RC"):
        group_labels = sorted(
            [label for label in labels if label.startswith(group)],
            key=lambda label: nav[label][1],
        )
        for a, b in zip(group_labels, group_labels[1:]):
            add_edge(a, b)

    by_y = {}
    for label in labels:
        by_y.setdefault(nav[label][1], {})[label[:2]] = label

    for row_nodes in by_y.values():
        if "LC" in row_nodes and "CC" in row_nodes:
            add_edge(row_nodes["LC"], row_nodes["CC"])
        if "CC" in row_nodes and "RC" in row_nodes:
            add_edge(row_nodes["CC"], row_nodes["RC"])

    return adj


def all_pairs_shortest_paths(adj):
    n = len(adj)
    distances = np.full((n, n), np.inf)
    for source in range(n):
        distances[source, source] = 0.0
        pq = [(0.0, source)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > distances[source, u]:
                continue
            for v, weight in adj[u]:
                if d + weight < distances[source, v]:
                    distances[source, v] = d + weight
                    heapq.heappush(pq, (d + weight, v))
    return distances


@st.cache_resource(show_spinner="Memuat data gudang & membangun graf lorong...")
def load_warehouse_context() -> WarehouseContext:
    storage_source = (
        DATA_DIR / "Storage_Location.csv"
        if (DATA_DIR / "Storage_Location.csv").exists()
        else f"{GITHUB_BASE}/Storage_Location.csv"
    )
    wave_source = (
        DATA_DIR / "Picking_Wave.csv"
        if (DATA_DIR / "Picking_Wave.csv").exists()
        else f"{GITHUB_BASE}/Picking_Wave.csv"
    )
    support_source = (
        DATA_DIR / "Support_Points_Navigation.csv"
        if (DATA_DIR / "Support_Points_Navigation.csv").exists()
        else f"{GITHUB_BASE}/Support_Points_Navigation.csv"
    )

    df_storage = pd.read_csv(storage_source)
    df_wave = pd.read_csv(wave_source, sep=";")
    df_support = pd.read_csv(support_source, sep=";")

    df_wave["locations"] = df_wave["locations"].astype(str).str.strip()
    df_storage["originalLocation"] = df_storage["originalLocation"].astype(str).str.strip()

    parsed = df_support["points_specified"].apply(parse_point)
    for col in ("X", "Y", "Z"):
        df_support[col] = pd.to_numeric(parsed[col], errors="coerce")

    df_storage = df_storage[df_storage["z"] == 1].reset_index(drop=True)
    df_storage["rack_block"] = df_storage["originalLocation"].apply(
        lambda loc: "-".join(loc.split("-")[:2])
    )
    df_wave = df_wave[
        df_wave["locations"].isin(df_storage["originalLocation"])
    ].reset_index(drop=True)

    nav = {
        str(row["labels"]).strip(): (float(row["X"]), float(row["Y"]))
        for _, row in df_support.iterrows()
    }
    labels = list(nav.keys())
    idx = {label: i for i, label in enumerate(labels)}

    xs = {}
    for label in labels:
        prefix = label.split("-")[0]
        if prefix not in xs:
            xs[prefix] = nav[label][0]

    adj = build_graph(labels, nav, idx)
    d_matrix = all_pairs_shortest_paths(adj)
    aisle_y = sorted({nav[label][1] for label in labels})
    nav_at = {(label[:2], nav[label][1]): label for label in labels}

    storages_raw = [
        [row["originalLocation"], float(row["x"]), float(row["y"])]
        for _, row in df_storage.iterrows()
    ]
    navs_raw = [[label, nav[label][0], nav[label][1]] for label in labels]

    return WarehouseContext(
        df_storage=df_storage,
        df_wave=df_wave,
        df_support=df_support,
        nav=nav,
        labels=labels,
        idx=idx,
        xs=xs,
        adj=adj,
        d_matrix=d_matrix,
        aisle_y=aisle_y,
        nav_at=nav_at,
        storages_raw=storages_raw,
        navs_raw=navs_raw,
    )


def access(x: float, y: float, ctx: WarehouseContext):
    ya = min(ctx.aisle_y, key=lambda aisle: abs(aisle - y))
    g1, g2 = ("LC", "CC") if x < ctx.xs["CC"] else ("CC", "RC")
    return ya, 0.0, ctx.nav_at[(g1, ya)], ctx.nav_at[(g2, ya)]


def get_distance_matrix(
    locs: np.ndarray,
    depot_loc: np.ndarray,
    ctx: WarehouseContext,
) -> np.ndarray:
    all_points = np.vstack([locs[:, :2], depot_loc[:2]])
    n = len(all_points)
    acc = []
    for x, y in all_points:
        ya, off, a, b = access(x, y, ctx)
        acc.append((x, ya, off, ctx.idx[a], ctx.idx[b], ctx.nav[a][0], ctx.nav[b][0]))

    m_dist = np.zeros((n, n))
    for i in range(n):
        xi, yi, oi, ai, bi, axi, bxi = acc[i]
        for j in range(i + 1, n):
            xj, yj, oj, aj, bj, axj, bxj = acc[j]
            if yi == yj and axi == axj:
                d = oi + oj + abs(xi - xj)
            else:
                d = np.inf
                for ei, exi in ((ai, axi), (bi, bxi)):
                    for ej, exj in ((aj, axj), (bj, bxj)):
                        d = min(d, abs(xi - exi) + ctx.d_matrix[ei, ej] + abs(xj - exj))
                d += oi + oj
            m_dist[i, j] = m_dist[j, i] = d
    return m_dist


def hitung_total_jarak(urutan_rute: list, m_dist: np.ndarray, depot_idx: int) -> float:
    if not urutan_rute:
        return 0.0
    jarak_total = float(m_dist[urutan_rute[0], depot_idx])
    for i in range(len(urutan_rute) - 1):
        jarak_total += float(m_dist[urutan_rute[i], urutan_rute[i + 1]])
    jarak_total += float(m_dist[urutan_rute[-1], depot_idx])
    return jarak_total


def inisialisasi_populasi(ukuran_populasi: int, jumlah_gen: int) -> list:
    populasi = []
    for _ in range(ukuran_populasi):
        individu = list(range(jumlah_gen))
        random.shuffle(individu)
        populasi.append(individu)
    return populasi


def seleksi_turnamen(populasi: list, jarak_populasi: list, ukuran_turnamen: int = 3) -> list:
    k = min(ukuran_turnamen, len(populasi))
    terpilih = random.sample(range(len(populasi)), k)
    terbaik_idx = min(terpilih, key=lambda idx: jarak_populasi[idx])
    return populasi[terbaik_idx]


def crossover_order(induk1: list, induk2: list) -> list:
    ukuran = len(induk1)
    if ukuran < 2:
        return induk1.copy()
    titik1, titik2 = sorted(random.sample(range(ukuran), 2))
    anak = [-1] * ukuran
    anak[titik1:titik2] = induk1[titik1:titik2]
    posisi = titik2
    for gen in induk2:
        if gen not in anak:
            if posisi >= ukuran:
                posisi = 0
            anak[posisi] = gen
            posisi += 1
    return anak


def mutasi_swap(individu: list, laju_mutasi: float) -> list:
    hasil = individu.copy()
    if len(hasil) < 2:
        return hasil
    for i in range(len(hasil)):
        if random.random() < laju_mutasi:
            j = random.randint(0, len(hasil) - 1)
            hasil[i], hasil[j] = hasil[j], hasil[i]
    return hasil


def jalankan_ga(jumlah_titik: int, m_dist: np.ndarray, params: GAParams) -> RouteResult:
    populasi = inisialisasi_populasi(params.ukuran_populasi, jumlah_titik)
    jarak_terbaik_global = float("inf")
    rute_terbaik_global = list(range(jumlah_titik))
    riwayat_jarak = []

    for _ in range(params.generasi_maks):
        jarak_populasi = [
            hitung_total_jarak(ind, m_dist, jumlah_titik) for ind in populasi
        ]
        min_jarak = min(jarak_populasi)
        if min_jarak < jarak_terbaik_global:
            jarak_terbaik_global = min_jarak
            rute_terbaik_global = populasi[jarak_populasi.index(min_jarak)].copy()
        riwayat_jarak.append(jarak_terbaik_global)

        populasi_baru = []
        for _ in range(params.ukuran_populasi):
            induk1 = seleksi_turnamen(populasi, jarak_populasi, params.ukuran_turnamen)
            induk2 = seleksi_turnamen(populasi, jarak_populasi, params.ukuran_turnamen)
            anak = crossover_order(induk1, induk2)
            anak = mutasi_swap(anak, params.laju_mutasi)
            populasi_baru.append(anak)
        populasi = populasi_baru

    return RouteResult(
        key="ga",
        short_label="GA",
        nama="Genetic Algorithm (GA)",
        rute=rute_terbaik_global,
        jarak=jarak_terbaik_global,
        riwayat=riwayat_jarak,
    )


def jalankan_nn(depot_idx: int, jumlah_lokasi: int, m_dist: np.ndarray) -> RouteResult:
    titik_belum_dikunjungi = list(range(jumlah_lokasi))
    rute_nn = []
    total_jarak_nn = 0.0
    posisi_sekarang_idx = depot_idx

    while titik_belum_dikunjungi:
        jarak_terdekat = float("inf")
        titik_selanjutnya_idx = -1
        indeks_dalam_list = -1

        for i, idx in enumerate(titik_belum_dikunjungi):
            jarak = float(m_dist[posisi_sekarang_idx, idx])
            if jarak < jarak_terdekat:
                jarak_terdekat = jarak
                titik_selanjutnya_idx = idx
                indeks_dalam_list = i

        rute_nn.append(titik_selanjutnya_idx)
        total_jarak_nn += jarak_terdekat
        posisi_sekarang_idx = titik_selanjutnya_idx
        titik_belum_dikunjungi.pop(indeks_dalam_list)

    total_jarak_nn += float(m_dist[posisi_sekarang_idx, depot_idx])
    return RouteResult(
        key="nn",
        short_label="NN",
        nama="Nearest Neighbor (NN)",
        rute=rute_nn,
        jarak=total_jarak_nn,
    )


def buat_tetangga_sa(rute: list) -> list:
    tetangga = rute.copy()
    n = len(tetangga)
    if n < 2:
        return tetangga

    i, j = sorted(random.sample(range(n), 2))
    if random.random() < 0.5:
        tetangga[i : j + 1] = reversed(tetangga[i : j + 1])
    else:
        tetangga[i], tetangga[j] = tetangga[j], tetangga[i]
    return tetangga


def jalankan_sa(jumlah_titik: int, m_dist: np.ndarray, params: SAParams) -> RouteResult:
    rute_sekarang = list(range(jumlah_titik))
    random.shuffle(rute_sekarang)
    jarak_sekarang = hitung_total_jarak(rute_sekarang, m_dist, jumlah_titik)

    rute_terbaik = rute_sekarang.copy()
    jarak_terbaik = jarak_sekarang
    riwayat_jarak = []
    suhu = params.suhu_awal

    while suhu > params.suhu_akhir:
        for _ in range(params.iterasi_per_suhu):
            rute_baru = buat_tetangga_sa(rute_sekarang)
            jarak_baru = hitung_total_jarak(rute_baru, m_dist, jumlah_titik)
            delta = jarak_baru - jarak_sekarang

            if delta < 0 or random.random() < math.exp(-delta / suhu):
                rute_sekarang = rute_baru
                jarak_sekarang = jarak_baru

                if jarak_sekarang < jarak_terbaik:
                    rute_terbaik = rute_sekarang.copy()
                    jarak_terbaik = jarak_sekarang

        riwayat_jarak.append(jarak_terbaik)
        suhu *= params.laju_pendinginan

    return RouteResult(
        key="sa",
        short_label="SA",
        nama="Simulated Annealing (SA)",
        rute=rute_terbaik,
        jarak=jarak_terbaik,
        riwayat=riwayat_jarak,
    )


def jalankan_aco(jumlah_titik: int, m_dist: np.ndarray, params: ACOParams) -> RouteResult:
    depot_idx = jumlah_titik
    n_total = jumlah_titik + 1

    feromon = np.ones((n_total, n_total), dtype=float)
    visibilitas = np.zeros((n_total, n_total), dtype=float)
    for i in range(n_total):
        for j in range(n_total):
            if i != j:
                visibilitas[i, j] = 1.0 / (m_dist[i, j] + 1e-6)

    rute_terbaik_global = list(range(jumlah_titik))
    jarak_terbaik_global = float("inf")
    riwayat_jarak = []

    for _ in range(params.iterasi_maks):
        rute_semua_semut = []
        jarak_semua_semut = []

        for _ in range(params.jumlah_semut):
            posisi_sekarang = depot_idx
            belum_dikunjungi = list(range(jumlah_titik))
            rute_semut = []

            while belum_dikunjungi:
                bobot = [
                    (feromon[posisi_sekarang, tujuan] ** params.alpha)
                    * (visibilitas[posisi_sekarang, tujuan] ** params.beta)
                    for tujuan in belum_dikunjungi
                ]
                total_bobot = sum(bobot)
                if total_bobot <= 0:
                    titik_berikutnya = random.choice(belum_dikunjungi)
                else:
                    titik_berikutnya = random.choices(
                        belum_dikunjungi, weights=bobot, k=1
                    )[0]

                rute_semut.append(titik_berikutnya)
                belum_dikunjungi.remove(titik_berikutnya)
                posisi_sekarang = titik_berikutnya

            jarak_semut = hitung_total_jarak(rute_semut, m_dist, depot_idx)
            rute_semua_semut.append(rute_semut)
            jarak_semua_semut.append(jarak_semut)

            if jarak_semut < jarak_terbaik_global:
                jarak_terbaik_global = jarak_semut
                rute_terbaik_global = rute_semut.copy()

        feromon *= 1.0 - params.rho

        for rute_semut, jarak_semut in zip(rute_semua_semut, jarak_semua_semut):
            delta_feromon = params.q / (jarak_semut + 1e-6)
            jalur_lengkap = [depot_idx] + rute_semut + [depot_idx]
            for k in range(len(jalur_lengkap) - 1):
                u, v = jalur_lengkap[k], jalur_lengkap[k + 1]
                feromon[u, v] += delta_feromon
                feromon[v, u] += delta_feromon

        riwayat_jarak.append(jarak_terbaik_global)

    return RouteResult(
        key="aco",
        short_label="ACO",
        nama="Ant Colony Optimization (ACO)",
        rute=rute_terbaik_global,
        jarak=jarak_terbaik_global,
        riwayat=riwayat_jarak,
    )


def get_path(p1: tuple, p2: tuple, ctx: WarehouseContext) -> list:
    x1, y1 = p1
    x2, y2 = p2

    ya1, _, a1, b1 = access(x1, y1, ctx)
    ya2, _, a2, b2 = access(x2, y2, ctx)

    axi, bxi = ctx.nav[a1][0], ctx.nav[b1][0]
    axj, bxj = ctx.nav[a2][0], ctx.nav[b2][0]

    if ya1 == ya2 and axi == axj:
        return [(x1, y1), (x1, ya1), (x2, ya1), (x2, y2)]

    best_d = float("inf")
    best_path = []

    for ei, exi in ((a1, axi), (b1, bxi)):
        for ej, exj in ((a2, axj), (b2, bxj)):
            d = abs(x1 - exi) + ctx.d_matrix[ctx.idx[ei], ctx.idx[ej]] + abs(x2 - exj)
            if d < best_d:
                best_d = d
                dist, prev, pq = {ei: 0.0}, {}, [(0.0, ei)]
                while pq:
                    du, u = heapq.heappop(pq)
                    if u == ej:
                        break
                    if du > dist.get(u, float("inf")):
                        continue
                    for v_idx, weight in ctx.adj[ctx.idx[u]]:
                        v = ctx.labels[v_idx]
                        if du + weight < dist.get(v, float("inf")):
                            dist[v] = du + weight
                            prev[v] = u
                            heapq.heappush(pq, (du + weight, v))
                if ej not in dist:
                    continue
                nodes = [ej]
                while nodes[-1] != ei:
                    nodes.append(prev[nodes[-1]])
                nodes.reverse()

                path = [(x1, y1), (x1, ya1), (exi, ya1)]
                for node in nodes:
                    if ctx.nav[node] not in path:
                        path.append(ctx.nav[node])
                if (exj, ya2) not in path:
                    path.append((exj, ya2))
                path.append((x2, ya2))
                path.append((x2, y2))
                best_path = path
    return best_path


def build_route_segments(
    rute: list,
    depot: np.ndarray,
    titik_kunjungan: np.ndarray,
    ctx: WarehouseContext,
) -> list:
    koordinat = [depot] + [titik_kunjungan[idx] for idx in rute] + [depot]
    segments = []
    for i in range(len(koordinat) - 1):
        p1 = (float(koordinat[i][0]), float(koordinat[i][1]))
        p2 = (float(koordinat[i + 1][0]), float(koordinat[i + 1][1]))
        path = get_path(p1, p2, ctx)
        if not path:
            path = [p1, (p2[0], p1[1]), p2]
        segments.append([[round(float(x), 1), round(float(y), 1)] for x, y in path])
    return segments


def figure_to_png_bytes(fig: plt.Figure, dpi: int = 100) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def buat_grafik_konvergensi(
    ga_res: RouteResult,
    sa_res: RouteResult,
    aco_res: RouteResult,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    configs = [
        (axes[0], ga_res, "#1f77b4", "Konvergensi Genetic Algorithm (GA)", "Generasi"),
        (axes[1], sa_res, "#2ca02c", "Konvergensi Simulated Annealing (SA)", "Langkah Pendinginan"),
        (axes[2], aco_res, "#ff7f0e", "Konvergensi Ant Colony Optimization (ACO)", "Iterasi"),
    ]

    for ax, result, color, title, xlabel in configs:
        history = result.riwayat or [result.jarak]
        ax.plot(
            np.arange(1, len(history) + 1),
            history,
            color=color,
            lw=2,
            label="Best Distance",
        )
        ax.axhline(
            y=result.jarak,
            color="red",
            linestyle="--",
            label=f"Min: {result.jarak:.2f} m",
        )
        ax.set_title(title, fontsize=13, weight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Total Jarak (meter)")
        ax.grid(True, linestyle="--", alpha=0.7)
        ax.legend()

    fig.tight_layout()
    return fig


def buat_visualisasi_rute(
    result: RouteResult,
    depot: np.ndarray,
    titik_kunjungan: np.ndarray,
    ctx: WarehouseContext,
    label_skenario: str,
) -> plt.Figure:
    koordinat_rute_lengkap = (
        [depot] + [titik_kunjungan[idx] for idx in result.rute] + [depot]
    )
    df_pos_floor = ctx.df_storage
    df_sup_floor = ctx.df_support[ctx.df_support["Z"] == 1.0]

    fig, ax = plt.subplots(figsize=(30, 20))

    block_width = 15
    storage_patches = [
        plt.Rectangle((x - block_width / 2, y - 15), block_width, 30)
        for x, y in zip(df_pos_floor["x"], df_pos_floor["y"])
    ]
    ax.add_collection(
        PatchCollection(
            storage_patches,
            edgecolor="black",
            facecolor="white",
            alpha=0.5,
            linewidth=1,
        )
    )

    if not df_sup_floor.empty:
        support_x = df_sup_floor["X"]
        support_y = df_sup_floor["Y"]
        support_labels = df_sup_floor["labels"]
        ax.scatter(
            support_x,
            support_y,
            color="lightgray",
            s=50,
            label="Support Points",
            zorder=2,
        )
        for sx, sy, label in zip(support_x, support_y, support_labels):
            ax.text(sx + 5, sy, label, fontsize=10, color="gray")

        for y_val in df_sup_floor["Y"].unique():
            points_on_y = df_sup_floor[df_sup_floor["Y"] == y_val].sort_values(by="X")
            if len(points_on_y) > 1:
                ax.plot(
                    points_on_y["X"],
                    points_on_y["Y"],
                    color="lightgray",
                    linestyle="--",
                    linewidth=1,
                    zorder=1,
                )

        for x_val in df_sup_floor["X"].unique():
            points_on_x = df_sup_floor[df_sup_floor["X"] == x_val].sort_values(by="Y")
            if len(points_on_x) > 1:
                ax.plot(
                    points_on_x["X"],
                    points_on_x["Y"],
                    color="lightgray",
                    linestyle="--",
                    linewidth=1,
                    zorder=1,
                )

    ax.scatter(
        depot[0],
        depot[1],
        color="green",
        s=400,
        marker="*",
        zorder=5,
        label="DEPOT",
    )
    ax.text(
        depot[0],
        depot[1] + 20,
        "DEPOT (Start/End)",
        color="green",
        weight="bold",
        fontsize=12,
        ha="center",
        bbox=dict(
            facecolor="white",
            edgecolor="green",
            boxstyle="round,pad=0.2",
            alpha=0.8,
        ),
    )

    for i in range(len(koordinat_rute_lengkap) - 1):
        p1 = koordinat_rute_lengkap[i]
        p2 = koordinat_rute_lengkap[i + 1]
        path = get_path((p1[0], p1[1]), (p2[0], p2[1]), ctx)
        if not path:
            path = [(p1[0], p1[1]), (p2[0], p1[1]), (p2[0], p2[1])]

        xs = [point[0] for point in path]
        ys = [point[1] for point in path]
        ax.plot(xs, ys, color="red", ls="-", lw=2.5, alpha=0.8, zorder=3)

        for k in range(len(path) - 1):
            if path[k] == path[k + 1]:
                continue
            mid_x = (path[k][0] + path[k + 1][0]) / 2
            mid_y = (path[k][1] + path[k + 1][1]) / 2
            dx = path[k + 1][0] - path[k][0]
            dy = path[k + 1][1] - path[k][1]
            length = np.hypot(dx, dy)
            if length > 20:
                dx /= length
                dy /= length
                ax.annotate(
                    "",
                    xy=(mid_x + dx * 5, mid_y + dy * 5),
                    xytext=(mid_x - dx * 5, mid_y - dy * 5),
                    arrowprops=dict(
                        arrowstyle="->, head_width=0.5, head_length=0.7",
                        color="red",
                        lw=2.5,
                        alpha=0.8,
                    ),
                    zorder=4,
                )

    for step_idx, point in enumerate(koordinat_rute_lengkap):
        if 0 < step_idx < len(koordinat_rute_lengkap) - 1:
            ax.text(
                point[0],
                point[1] + 25,
                f"Step {step_idx}",
                color="white",
                fontsize=10,
                weight="bold",
                ha="center",
                bbox=dict(
                    facecolor="red",
                    edgecolor="darkred",
                    boxstyle="round,pad=0.3",
                    alpha=0.9,
                ),
                zorder=5,
            )

    ax.set_xticks([])
    ax.set_yticks([])

    margin = 100
    ax.set_xlim(df_pos_floor["x"].min() - margin, df_pos_floor["x"].max() + margin)
    ax.set_ylim(df_pos_floor["y"].min() - margin, df_pos_floor["y"].max() + margin)

    ax.set_title(
        f"Visualisasi Rute ({result.nama}) via Lorong | {label_skenario} | Z=1\n"
        f"Total Jarak = {result.jarak:.2f} m",
        fontsize=18,
        weight="bold",
    )

    red_line = mlines.Line2D(
        [],
        [],
        color="red",
        marker=">",
        linestyle="-",
        lw=2.5,
        label="Rute Kunjungan (Lorong)",
    )
    depot_marker = mlines.Line2D(
        [],
        [],
        color="green",
        marker="*",
        linestyle="None",
        markersize=15,
        label="Depot / Titik Awal",
    )
    ax.legend(handles=[red_line, depot_marker], loc="upper right", fontsize=12)
    fig.tight_layout()
    return fig


def resolve_selected_racks(selected_codes: list, df_storage: pd.DataFrame) -> pd.DataFrame:
    rows = []
    seen = set()
    for code in selected_codes:
        code_clean = str(code).strip().upper()
        exact = df_storage[df_storage["originalLocation"].str.upper() == code_clean]
        if not exact.empty:
            record = exact.iloc[0]
            loc = record["originalLocation"]
            if loc not in seen:
                seen.add(loc)
                rows.append(
                    {
                        "displayLocation": loc,
                        "originalLocation": loc,
                        "x": float(record["x"]),
                        "y": float(record["y"]),
                        "z": float(record["z"]),
                    }
                )
            continue

        block_matches = df_storage[df_storage["rack_block"].str.upper() == code_clean]
        if not block_matches.empty:
            middle = block_matches[
                block_matches["originalLocation"].str.endswith("-12")
            ]
            record = middle.iloc[0] if not middle.empty else block_matches.iloc[0]
            loc = record["originalLocation"]
            if loc not in seen:
                seen.add(loc)
                rows.append(
                    {
                        "displayLocation": f"{code_clean} ({loc})",
                        "originalLocation": loc,
                        "x": float(record["x"]),
                        "y": float(record["y"]),
                        "z": float(record["z"]),
                    }
                )
    return pd.DataFrame(rows)


def buat_tabel_perbandingan(results: list[RouteResult], jarak_awal: float) -> pd.DataFrame:
    records = []
    for res in results:
        penghematan = (
            (jarak_awal - res.jarak) / jarak_awal * 100.0 if jarak_awal > 0 else 0.0
        )
        records.append(
            {
                "Algoritma": res.nama,
                "Total Jarak (m)": round(res.jarak, 2),
                "Penghematan (%)": round(penghematan, 2),
            }
        )
    return pd.DataFrame(records)


def format_rute_kunjungan(rute: list, df_rute: pd.DataFrame) -> str:
    lokasi = df_rute.iloc[rute]["originalLocation"].tolist()
    return " -> ".join(["DEPOT"] + lokasi + ["DEPOT"])


def init_session_state():
    defaults = {
        "view": "main",
        "selected_all": False,
        "selected_racks": [],
        "label_skenario": "Custom",
        "sync_version": 0,
        "result_version": 0,
        "last_nonce": None,
        "hasil_optimasi": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def execute_optimization(
    df_rute: pd.DataFrame,
    depot: np.ndarray,
    depot_label: str,
    label_skenario: str,
    ctx: WarehouseContext,
    ga_params: GAParams,
    sa_params: SAParams,
    aco_params: ACOParams,
    seed_val: int | None,
) -> dict:
    if seed_val is not None:
        random.seed(seed_val)
        np.random.seed(seed_val)

    titik_kunjungan = df_rute[["x", "y", "z"]].values
    jumlah_titik = len(titik_kunjungan)
    m_dist = get_distance_matrix(titik_kunjungan, depot[:2], ctx)

    rute_awal_idx = list(range(jumlah_titik))
    awal_res = RouteResult(
        key="awal",
        short_label="Rute Awal",
        nama="Rute Awal (Tanpa Optimasi)",
        rute=rute_awal_idx,
        jarak=hitung_total_jarak(rute_awal_idx, m_dist, jumlah_titik),
    )
    nn_res = jalankan_nn(jumlah_titik, jumlah_titik, m_dist)
    ga_res = jalankan_ga(jumlah_titik, m_dist, ga_params)
    sa_res = jalankan_sa(jumlah_titik, m_dist, sa_params)
    aco_res = jalankan_aco(jumlah_titik, m_dist, aco_params)

    ordered_results = [awal_res, nn_res, ga_res, sa_res, aco_res]
    df_perbandingan = buat_tabel_perbandingan(ordered_results, awal_res.jarak)

    routes_payload = {}
    for res in ordered_results:
        routes_payload[res.key] = {
            "route": res.rute,
            "dist": round(float(res.jarak), 4),
            "hist": [round(float(v), 4) for v in (res.riwayat or [])],
            "segments": build_route_segments(res.rute, depot, titik_kunjungan, ctx),
        }

    return {
        "results": ordered_results,
        "df_perbandingan": df_perbandingan,
        "df_rute": df_rute,
        "titik_kunjungan": titik_kunjungan,
        "depot": depot,
        "depot_label": depot_label,
        "label_skenario": label_skenario,
        "ui_payload": {
            "names": df_rute["originalLocation"].tolist(),
            "routes": routes_payload,
        },
    }


def render_sidebar(ctx: WarehouseContext):
    with st.sidebar:
        st.header("Konfigurasi Gudang & Algoritma")

        df_sup_z1 = ctx.df_support[ctx.df_support["Z"] == 1.0].reset_index(drop=True)
        default_depot_idx = 26 if len(df_sup_z1) > 26 else 0
        depot_options = [
            f"{row['labels']} ({int(row['X'])}, {int(row['Y'])}, Z={int(row['Z'])})"
            for _, row in df_sup_z1.iterrows()
        ]
        selected_depot = st.selectbox(
            "Titik Awal / Depot (Z = 1):",
            options=depot_options,
            index=default_depot_idx,
        )
        depot_row = df_sup_z1.iloc[depot_options.index(selected_depot)]
        depot = np.array(
            [float(depot_row["X"]), float(depot_row["Y"]), float(depot_row["Z"])]
        )

        st.divider()
        st.subheader("Preset Picking Wave")
        wave_counts = (
            ctx.df_wave.groupby("waveNumber")["locations"]
            .nunique()
            .reset_index()
            .rename(columns={"locations": "jumlah_lokasi"})
        )
        wave_map = dict(zip(wave_counts["waveNumber"], wave_counts["jumlah_lokasi"]))
        wave_list = list(wave_map.keys())
        default_wave_idx = wave_list.index(33168) if 33168 in wave_list else 0

        selected_wave = st.selectbox(
            "Pilih Picking Wave (Z = 1):",
            options=wave_list,
            index=default_wave_idx,
            format_func=lambda w: f"Wave {w} ({wave_map[w]} lokasi unik)",
        )
        load_wave_clicked = st.button("Muat Picking Wave ke Daftar", width="stretch")

        st.divider()
        with st.expander("Genetic Algorithm (GA)", expanded=True):
            ga_params = GAParams(
                generasi_maks=st.slider("Generasi Maksimum", 20, 500, 150, step=10),
                ukuran_populasi=st.slider("Ukuran Populasi", 10, 200, 50, step=10),
                laju_mutasi=st.slider("Laju Mutasi", 0.01, 0.50, 0.10, step=0.01),
                ukuran_turnamen=st.slider("Ukuran Turnamen", 2, 10, 3, step=1),
            )

        with st.expander("Simulated Annealing (SA)", expanded=False):
            sa_params = SAParams(
                suhu_awal=float(
                    st.number_input("Suhu Awal", 10.0, 10000.0, 1000.0, step=100.0)
                ),
                suhu_akhir=float(
                    st.select_slider(
                        "Suhu Akhir",
                        options=[1e-4, 1e-3, 1e-2, 1e-1],
                        value=1e-3,
                    )
                ),
                laju_pendinginan=st.slider(
                    "Laju Pendinginan", 0.85, 0.99, 0.98, step=0.01
                ),
                iterasi_per_suhu=st.slider("Iterasi per Suhu", 5, 100, 20, step=5),
            )

        with st.expander("Ant Colony Optimization (ACO)", expanded=False):
            aco_params = ACOParams(
                jumlah_semut=st.slider("Jumlah Semut", 5, 100, 30, step=5),
                iterasi_maks=st.slider("Iterasi Maksimum", 20, 300, 100, step=10),
                alpha=st.slider("Alpha (Bobot Feromon)", 0.1, 5.0, 1.0, step=0.1),
                beta=st.slider("Beta (Bobot Visibilitas)", 0.1, 5.0, 2.0, step=0.1),
                rho=st.slider("Rho (Evaporasi)", 0.05, 0.95, 0.50, step=0.05),
                q=float(st.number_input("Konstanta Q", 10.0, 1000.0, 100.0, step=10.0)),
            )

        use_seed = st.checkbox("Gunakan Random Seed Tetap", value=False)
        seed_val = (
            int(st.number_input("Random Seed", value=42, step=1)) if use_seed else None
        )

        rerun_clicked = False
        if st.session_state["view"] == "res" and st.session_state["hasil_optimasi"]:
            st.divider()
            rerun_clicked = st.button(
                "Hitung Ulang dengan Parameter Ini",
                type="primary",
                width="stretch",
            )

    if load_wave_clicked:
        wave_locs = (
            ctx.df_wave[ctx.df_wave["waveNumber"] == selected_wave]["locations"]
            .unique()
            .tolist()
        )
        st.session_state["selected_all"] = False
        st.session_state["selected_racks"] = wave_locs
        st.session_state["label_skenario"] = f"Wave {selected_wave}"
        st.session_state["view"] = "main"
        st.session_state["sync_version"] += 1
        st.rerun()

    return (
        depot,
        str(depot_row["labels"]),
        ga_params,
        sa_params,
        aco_params,
        seed_val,
        rerun_clicked,
    )


def get_active_racks(ctx: WarehouseContext) -> list:
    if st.session_state["selected_all"]:
        return ctx.df_storage["originalLocation"].tolist()
    return st.session_state["selected_racks"]


def render_coordinate_preview(ctx: WarehouseContext):
    active_racks = get_active_racks(ctx)
    if not active_racks:
        return
    df_rute = resolve_selected_racks(active_racks, ctx.df_storage)
    if df_rute.empty:
        return
    with st.expander(
        f"Lihat Daftar & Koordinat {len(df_rute)} Storage Terpilih (Lantai Z = 1)",
        expanded=False,
    ):
        df_preview = df_rute.copy()
        df_preview.index = np.arange(1, len(df_preview) + 1)
        df_preview.index.name = "No"
        st.dataframe(
            df_preview[["displayLocation", "originalLocation", "x", "y", "z"]].rename(
                columns={
                    "displayLocation": "Rak Dipilih",
                    "originalLocation": "Kode Storage_Location",
                    "x": "X (m)",
                    "y": "Y (m)",
                    "z": "Z",
                }
            ),
            width="stretch",
        )


def render_supplementary_results(data: dict, ctx: WarehouseContext):
    results: list[RouteResult] = data["results"]
    best_res = min(results[1:], key=lambda r: r.jarak)

    st.divider()
    st.subheader("Ringkasan Perbandingan Semua Algoritma")
    st.success(
        f"Rute paling efisien dicapai oleh **{best_res.nama}** dengan total jarak "
        f"**{best_res.jarak:.2f} meter** dari Depot **{data['depot_label']}**."
    )
    st.dataframe(data["df_perbandingan"], width="stretch", hide_index=True)

    with st.expander(
        "Detail Urutan Rute, Grafik Konvergensi 3-Panel & Peta Matplotlib (Gaya Notebook)",
        expanded=False,
    ):
        for res in results:
            st.markdown(f"**{res.nama} ({res.jarak:.2f} m):**")
            st.code(format_rute_kunjungan(res.rute, data["df_rute"]), language="text")

        st.markdown("**Grafik Konvergensi 3-Panel (GA, SA, ACO):**")
        conv_png = figure_to_png_bytes(
            buat_grafik_konvergensi(results[2], results[3], results[4]),
            dpi=120,
        )
        st.image(conv_png, width="stretch")

        st.markdown("**Peta Rute Matplotlib (Gaya Notebook):**")
        selected_algo_name = st.selectbox(
            "Pilih Algoritma untuk Peta Matplotlib:",
            options=[res.nama for res in results],
            index=2,
        )
        selected_res = next(res for res in results if res.nama == selected_algo_name)
        map_png = figure_to_png_bytes(
            buat_visualisasi_rute(
                selected_res,
                data["depot"],
                data["titik_kunjungan"],
                ctx,
                data["label_skenario"],
            ),
            dpi=90,
        )
        st.image(map_png, width="stretch")


def handle_ui_action(
    action: dict | None,
    ctx: WarehouseContext,
    depot: np.ndarray,
    depot_label: str,
    ga_params: GAParams,
    sa_params: SAParams,
    aco_params: ACOParams,
    seed_val: int | None,
):
    if not action or not isinstance(action, dict):
        return
    nonce = action.get("nonce")
    if nonce is not None and nonce == st.session_state["last_nonce"]:
        return
    st.session_state["last_nonce"] = nonce

    action_type = action.get("type")
    if action_type == "sync":
        st.session_state["selected_all"] = bool(action.get("all", False))
        st.session_state["selected_racks"] = list(action.get("list", []))
        count = (
            len(ctx.df_storage)
            if st.session_state["selected_all"]
            else len(st.session_state["selected_racks"])
        )
        st.session_state["label_skenario"] = (
            "All Storage" if st.session_state["selected_all"] else f"Custom ({count} Rak)"
        )
        st.session_state["view"] = "main"
        st.session_state["sync_version"] += 1
        st.rerun()

    if action_type == "back":
        st.session_state["view"] = "main"
        st.session_state["sync_version"] += 1
        st.rerun()

    if action_type == "generate":
        selected_all = bool(action.get("all", False))
        selected_list = list(action.get("list", []))
        st.session_state["selected_all"] = selected_all
        st.session_state["selected_racks"] = selected_list

        racks = (
            ctx.df_storage["originalLocation"].tolist()
            if selected_all
            else selected_list
        )
        df_rute = resolve_selected_racks(racks, ctx.df_storage)
        if df_rute.empty:
            st.warning("Silakan pilih minimal 1 storage pada lantai Z = 1.")
            return

        label = st.session_state["label_skenario"]
        if selected_all:
            label = "All Storage"
        elif not label.startswith("Wave "):
            label = f"Custom ({len(df_rute)} Rak)"

        st.session_state["hasil_optimasi"] = execute_optimization(
            df_rute=df_rute,
            depot=depot,
            depot_label=depot_label,
            label_skenario=label,
            ctx=ctx,
            ga_params=ga_params,
            sa_params=sa_params,
            aco_params=aco_params,
            seed_val=seed_val,
        )
        st.session_state["view"] = "res"
        st.session_state["sync_version"] += 1
        st.session_state["result_version"] += 1
        st.rerun()


def main():
    init_session_state()
    st.markdown(HOST_CSS, unsafe_allow_html=True)

    ctx = load_warehouse_context()
    depot, depot_label, ga_params, sa_params, aco_params, seed_val, rerun_clicked = (
        render_sidebar(ctx)
    )

    if rerun_clicked:
        active_racks = get_active_racks(ctx)
        df_rute = resolve_selected_racks(active_racks, ctx.df_storage)
        if not df_rute.empty:
            st.session_state["hasil_optimasi"] = execute_optimization(
                df_rute=df_rute,
                depot=depot,
                depot_label=depot_label,
                label_skenario=st.session_state["label_skenario"],
                ctx=ctx,
                ga_params=ga_params,
                sa_params=sa_params,
                aco_params=aco_params,
                seed_val=seed_val,
            )
            st.session_state["sync_version"] += 1
            st.session_state["result_version"] += 1
            st.rerun()

    hasil = st.session_state["hasil_optimasi"]
    component_data = {
        "storages": ctx.storages_raw,
        "navs": ctx.navs_raw,
        "depot": [float(depot[0]), float(depot[1]), depot_label],
        "view": st.session_state["view"],
        "selectedAll": st.session_state["selected_all"],
        "selectedList": st.session_state["selected_racks"],
        "syncVersion": st.session_state["sync_version"],
        "resultVersion": st.session_state["result_version"],
        "result": hasil["ui_payload"] if hasil else None,
    }

    ui_result = WAREHOUSE_UI(
        key="warehouse_ui",
        data=component_data,
        on_action_change=lambda: None,
        width="stretch",
        height="content",
    )

    handle_ui_action(
        action=ui_result.get("action") if ui_result else None,
        ctx=ctx,
        depot=depot,
        depot_label=depot_label,
        ga_params=ga_params,
        sa_params=sa_params,
        aco_params=aco_params,
        seed_val=seed_val,
    )

    if st.session_state["view"] == "res" and hasil:
        render_supplementary_results(hasil, ctx)
    else:
        render_coordinate_preview(ctx)


if __name__ == "__main__":
    main()
