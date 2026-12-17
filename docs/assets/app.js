// RitzRL-SQD results explorer. Every number shown is read from data/results.json.
import * as THREE from "three";
import { OrbitControls } from "../vendor/OrbitControls.js";

const COLORS = { // Okabe-Ito
  more_shots: "#0072B2", random: "#9aa0aa", heuristic: "#56B4E9", ritzrl: "#CC79A7",
  pt2: "#E69F00", sci: "#009E73", selector: "#D55E00", mle: "#F0E442",
  pt2_diag: "#000000", pt2_random: "#6b4f2a",
};
const NS = "http://www.w3.org/2000/svg";
const $ = (s) => document.querySelector(s);
const fmt = (x, d = 2) => (x == null || !isFinite(x) ? "n/a" : x.toFixed(d));
const pct = (p) => `${+(p * 100).toFixed(1)}%`;

const S = { D: null, r: 0, P: "0.05", shown: new Set() };

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function txt(parent, x, y, s, attrs = {}) { const t = el("text", { x, y, ...attrs }, parent); t.textContent = s; return t; }
const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
const logs = (d0, d1, r0, r1) => { const a = Math.log10(d0), b = Math.log10(d1); return (v) => r0 + ((Math.log10(Math.max(v, d0)) - a) / (b - a)) * (r1 - r0); };
function pathOf(pts) { let d = "", pen = false; for (const p of pts) { if (!p) { pen = false; continue; } d += (pen ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1); pen = true; } return d; }
const label = (m) => S.D.methods.find((x) => x.id === m)?.label ?? m;

// ---------- tooltip ----------
const tip = $("#tip");
function showTip(ev, html) {
  tip.innerHTML = html; tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
  if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => { tip.hidden = true; };
const row = (k, v, c) => `<div class="r"><span>${c ? `<i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${c};margin-right:6px"></i>` : ""}${k}</span><span>${v}</span></div>`;

// ---------- controls ----------
// noise keys exactly as written in results.json (e.g. "0.0", "0.05")
const noiseKeys = () => Object.keys(S.D.err).sort((a, b) => +a - +b);
function buildControls() {
  const np = $("#noise-pills");
  for (const key of noiseKeys()) {
    const p = +key, b = document.createElement("button");
    b.className = "pill"; b.setAttribute("role", "radio"); b.dataset.p = key;
    b.textContent = p === 0 ? "No noise" : `${pct(p)} readout noise`;
    b.onclick = () => { S.P = key; update(); };
    np.appendChild(b);
  }
  const mp = $("#method-pills");
  for (const m of S.D.methods) {
    const b = document.createElement("button");
    b.className = "pill"; b.dataset.m = m.id;
    b.innerHTML = `<span class="sw" style="background:${COLORS[m.id]}"></span>${m.label}`;
    b.onclick = () => { S.shown.has(m.id) ? S.shown.delete(m.id) : S.shown.add(m.id); if (!S.shown.size) S.shown.add(m.id); update(); };
    mp.appendChild(b);
  }
}
function syncControls() {
  document.querySelectorAll("#noise-pills .pill").forEach((b) => b.setAttribute("aria-checked", b.dataset.p === S.P));
  document.querySelectorAll("#method-pills .pill").forEach((b) => b.setAttribute("aria-pressed", S.shown.has(b.dataset.m)));
}

// ---------- potential energy curve ----------
function drawPES() {
  const D = S.D, host = $("#pes"); host.innerHTML = "";
  const W = 680, H = 380, m = { l: 64, r: 18, t: 14, b: 40 };
  const s = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Energy versus bond length" }, host);
  const xs = lin(0.95, 2.45, m.l, W - m.r);
  const fci = D.exact.fci, hf = D.exact.hf;
  const lo = Math.min(...fci) - 0.03, hi = Math.max(...hf) + 0.03;
  const ys = lin(lo, hi, H - m.b, m.t);
  const g = el("g", { class: "grid" }, s), ax = el("g", { class: "axis" }, s);
  for (let v = Math.ceil(lo * 10) / 10; v <= hi; v += 0.1) {
    el("line", { x1: m.l, x2: W - m.r, y1: ys(v), y2: ys(v) }, g);
    txt(ax, m.l - 8, ys(v) + 4, v.toFixed(1), { "text-anchor": "end", class: "num" });
  }
  for (let v = 1.0; v <= 2.41; v += 0.2) txt(ax, xs(v), H - m.b + 18, v.toFixed(1), { "text-anchor": "middle", class: "num" });
  txt(ax, (m.l + W - m.r) / 2, H - 4, "N–N distance (Å)", { "text-anchor": "middle" });
  txt(ax, 14, (m.t + H - m.b) / 2, "Energy (Hartree)", { "text-anchor": "middle", transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})` });
  // held-out ticks
  D.rs.forEach((r, i) => el("line", { x1: xs(r), x2: xs(r), y1: H - m.b, y2: H - m.b + 6, stroke: D.held[i] ? "#009E73" : "#c3c7cf", "stroke-width": D.held[i] ? 2 : 1 }, ax));
  const clip = el("clipPath", { id: "pesclip" }, el("defs", {}, s));
  el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b }, clip);
  const plot = el("g", { "clip-path": "url(#pesclip)" }, s);
  const line = (vals, attrs) => el("path", { d: pathOf(D.rs.map((r, i) => (vals[i] == null ? null : [xs(r), ys(vals[i])]))), fill: "none", "stroke-width": 1.6, ...attrs }, plot);
  line(hf, { stroke: "#9aa0aa", "stroke-dasharray": "5 4" });
  line(D.exact.ccsd, { stroke: "#56B4E9", "stroke-dasharray": "2 3", "stroke-width": 1.8 });
  line(D.vqe[S.P], { stroke: "#7b8291", "stroke-dasharray": "8 3 2 3" });
  for (const mth of S.shown) {
    const st = D.err[S.P][mth]; if (!st) continue;
    const e = D.rs.map((r, i) => (st[i] ? fci[i] + st[i].mean / 1000 : null));
    line(e, { stroke: COLORS[mth], "stroke-width": 1.8 });
    D.rs.forEach((r, i) => e[i] != null && el("circle", { cx: xs(r), cy: ys(e[i]), r: 2.6, fill: COLORS[mth] }, plot));
  }
  line(fci, { stroke: "#16181d", "stroke-width": 2.2 });
  // legend
  const lg = el("g", { transform: `translate(${W - m.r - 168},${m.t + 6})` }, s);
  [["Exact (FCI)", "#16181d", ""], ["Hartree-Fock", "#9aa0aa", "5 4"], ["CCSD", "#56B4E9", "2 3"], ["VQE model", "#7b8291", "8 3 2 3"]].forEach(([n, c, da], k) => {
    el("line", { x1: 0, x2: 22, y1: k * 17, y2: k * 17, stroke: c, "stroke-width": 2, "stroke-dasharray": da || null }, lg);
    txt(lg, 28, k * 17 + 4, n);
  });
  // cursor
  const r = D.rs[S.r];
  el("line", { class: "cursor", x1: xs(r), x2: xs(r), y1: m.t, y2: H - m.b }, s);
  el("circle", { cx: xs(r), cy: ys(fci[S.r]), r: 5, fill: "#fff", stroke: "#16181d", "stroke-width": 2 }, s);
  S.pes = { xs, W };
}
function pesHover(ev) {
  const D = S.D, i = pesPick(ev), fci = D.exact.fci, st = D.err[S.P];
  let h = `<div class="h">${D.rs[i].toFixed(2)} Å · ${D.held[i] ? "held out" : "training"}</div>` + row("Exact (FCI)", fmt(fci[i], 4)) + row("Hartree-Fock", fmt(D.exact.hf[i], 4)) + row("CCSD", D.exact.ccsd[i] == null ? "did not converge" : fmt(D.exact.ccsd[i], 4)) + row("VQE model", fmt(D.vqe[S.P][i], 4));
  for (const mth of S.shown) if (st[mth][i]) h += row(label(mth), fmt(fci[i] + st[mth][i].mean / 1000, 4), COLORS[mth]);
  showTip(ev, h);
}
function pesPick(ev) {
  const host = $("#pes"), b = host.getBoundingClientRect(), { xs, W } = S.pes, x = ((ev.clientX - b.left) / b.width) * W;
  let best = 0; S.D.rs.forEach((rr, i) => { if (Math.abs(xs(rr) - x) < Math.abs(xs(S.D.rs[best]) - x)) best = i; });
  return best;
}
function bindPES() {
  const host = $("#pes"); let drag = false;
  host.addEventListener("pointerdown", (ev) => { drag = true; host.setPointerCapture(ev.pointerId); setR(pesPick(ev)); });
  host.addEventListener("pointerup", () => { drag = false; });
  host.addEventListener("pointercancel", () => { drag = false; });
  host.addEventListener("pointermove", (ev) => { const i = pesPick(ev); if (drag && i !== S.r) setR(i); pesHover(ev); });
  host.addEventListener("pointerleave", hideTip);
  host.addEventListener("keydown", (e) => { if (e.key === "ArrowLeft") { setR(S.r - 1); e.preventDefault(); } if (e.key === "ArrowRight") { setR(S.r + 1); e.preventDefault(); } });
}

// ---------- error vs bond length ----------
function drawErr() {
  const D = S.D, host = $("#err"); host.innerHTML = "";
  const W = 560, H = 320, m = { l: 48, r: 14, t: 12, b: 40 };
  const s = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Final error versus bond length for each method" }, host);
  const xs = lin(0.95, 2.45, m.l, W - m.r), ys = logs(1, 80, H - m.b, m.t);
  const g = el("g", { class: "grid" }, s), ax = el("g", { class: "axis" }, s);
  [1, 2, 5, 10, 20, 50].forEach((v) => { el("line", { x1: m.l, x2: W - m.r, y1: ys(v), y2: ys(v) }, g); txt(ax, m.l - 8, ys(v) + 4, v, { "text-anchor": "end", class: "num" }); });
  for (let v = 1.0; v <= 2.41; v += 0.2) txt(ax, xs(v), H - m.b + 18, v.toFixed(1), { "text-anchor": "middle", class: "num" });
  txt(ax, (m.l + W - m.r) / 2, H - 4, "N–N distance (Å)", { "text-anchor": "middle" });
  el("rect", { class: "band", x: m.l, y: ys(D.chem_acc_mha), width: W - m.l - m.r, height: H - m.b - ys(D.chem_acc_mha) }, s);
  txt(s, m.l + 6, ys(D.chem_acc_mha) - 5, "chemical accuracy, 1.6 mHa", { class: "bandlab" });
  el("line", { class: "cursor", x1: xs(D.rs[S.r]), x2: xs(D.rs[S.r]), y1: m.t, y2: H - m.b, "stroke-dasharray": "3 3" }, s);
  const st = D.err[S.P];
  for (const mm of D.methods) {
    const mth = mm.id, on = S.shown.has(mth), a = st[mth];
    const pts = D.rs.map((r, i) => (a[i] ? [xs(r), ys(a[i].mean)] : null));
    const gg = el("g", { class: on ? "" : "dim" }, s);
    el("path", { d: pathOf(pts), fill: "none", stroke: COLORS[mth], "stroke-width": on ? 2 : 1.2 }, gg);
    D.rs.forEach((r, i) => {
      if (!a[i]) return;
      if (on && a[i].n > 1) el("line", { x1: xs(r), x2: xs(r), y1: ys(Math.max(1, a[i].mean - a[i].sd)), y2: ys(a[i].mean + a[i].sd), stroke: COLORS[mth], "stroke-width": 1 }, gg);
      const c = el("circle", { cx: xs(r), cy: ys(a[i].mean), r: on ? 3.4 : 2, fill: D.held[i] ? COLORS[mth] : "#fff", stroke: COLORS[mth], "stroke-width": 1.5 }, gg);
      c.addEventListener("pointermove", (ev) => showTip(ev, `<div class="h">${label(mth)}</div>` + row("Bond length", `${r.toFixed(2)} Å`) + row("Mean error", `${fmt(a[i].mean)} mHa`) + row("Spread (sd)", `${fmt(a[i].sd)} mHa`) + row("Seeds", a[i].n) + row("Split", D.held[i] ? "held out" : "training")));
      c.addEventListener("pointerleave", hideTip);
      c.addEventListener("click", () => setR(i));
    });
  }
  txt(s, W - m.r, m.t + 4, "filled: held-out bond length", { "text-anchor": "end" });
}

// ---------- error as subspace grows ----------
function drawRace() {
  const D = S.D, host = $("#race"); host.innerHTML = "";
  const W = 560, H = 320, m = { l: 48, r: 14, t: 12, b: 40 };
  const s = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Error versus number of strings at the selected bond length" }, host);
  const tr = D.traj[S.P];
  let nmin = Infinity, nmax = 0, emax = 2;
  for (const mth of Object.keys(tr)) { const t = tr[mth][S.r]; if (!t) continue; nmin = Math.min(nmin, ...t.n); nmax = Math.max(nmax, ...t.n); emax = Math.max(emax, ...t.err); }
  nmin = Math.min(nmin, 1);
  const xs = lin(nmin, nmax, m.l, W - m.r), ys = logs(1, Math.max(80, emax * 1.2), H - m.b, m.t);
  const g = el("g", { class: "grid" }, s), ax = el("g", { class: "axis" }, s);
  [1, 2, 5, 10, 20, 50, 100, 200].filter((v) => v <= Math.max(80, emax * 1.2)).forEach((v) => { el("line", { x1: m.l, x2: W - m.r, y1: ys(v), y2: ys(v) }, g); txt(ax, m.l - 8, ys(v) + 4, v, { "text-anchor": "end", class: "num" }); });
  for (let v = 0; v <= nmax; v += 20) if (v >= nmin) txt(ax, xs(v), H - m.b + 18, v, { "text-anchor": "middle", class: "num" });
  txt(ax, (m.l + W - m.r) / 2, H - 4, "Strings per spin in the subspace", { "text-anchor": "middle" });
  el("rect", { class: "band", x: m.l, y: ys(D.chem_acc_mha), width: W - m.l - m.r, height: H - m.b - ys(D.chem_acc_mha) }, s);
  for (const mm of D.methods) {
    const mth = mm.id, t = tr[mth][S.r]; if (!t) continue;
    const on = S.shown.has(mth), gg = el("g", { class: on ? "" : "dim" }, s);
    el("path", { d: pathOf(t.n.map((n, k) => [xs(n), ys(t.err[k])])), fill: "none", stroke: COLORS[mth], "stroke-width": on ? 2 : 1.2 }, gg);
    t.n.forEach((n, k) => {
      const c = el("circle", { cx: xs(n), cy: ys(t.err[k]), r: on ? 3.2 : 2, fill: COLORS[mth] }, gg);
      c.addEventListener("pointermove", (ev) => showTip(ev, `<div class="h">${label(mth)}</div>` + row("Strings per spin", n) + row("Determinants", (n * n).toLocaleString()) + row("Mean error", `${fmt(t.err[k])} mHa`)));
      c.addEventListener("pointerleave", hideTip);
    });
  }
  $("#race-title").textContent = `Error as the subspace grows, ${D.rs[S.r].toFixed(2)} Å`;
}

// ---------- molecule ----------
const M = {};
function initMol() {
  const host = $("#mol");
  const R = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  R.setPixelRatio(Math.min(devicePixelRatio, 2));
  host.appendChild(R.domElement);
  const scene = new THREE.Scene();
  const cam = new THREE.PerspectiveCamera(35, 1, 0.1, 100); cam.position.set(0, 1.2, 7.5);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xc8ccd6, 1.6));
  const dl = new THREE.DirectionalLight(0xffffff, 1.6); dl.position.set(3, 5, 4); scene.add(dl);
  const atomMat = new THREE.MeshStandardMaterial({ color: 0x3050f8, roughness: 0.35, metalness: 0.05 });
  const a1 = new THREE.Mesh(new THREE.SphereGeometry(0.55, 48, 32), atomMat), a2 = a1.clone();
  const bondMat = new THREE.MeshStandardMaterial({ color: 0x9aa3b5, roughness: 0.5, transparent: true });
  const bonds = [0, 1, 2].map(() => new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 1, 20), bondMat));
  bonds.forEach((b) => { b.rotation.z = Math.PI / 2; scene.add(b); });
  scene.add(a1, a2);
  const ctl = new OrbitControls(cam, R.domElement); ctl.enableDamping = true; ctl.enablePan = false; ctl.minDistance = 4; ctl.maxDistance = 14;
  const cloud = new THREE.Group(); scene.add(cloud);
  const mkMat = (c) => new THREE.MeshStandardMaterial({ color: c, transparent: true, opacity: 0.42, roughness: 0.6, side: THREE.DoubleSide, depthWrite: false });
  Object.assign(M, { host, R, scene, cam, a1, a2, bonds, bondMat, ctl, cur: 1.75, target: 1.75, cloud, matPlus: mkMat(0x0072b2), matMinus: mkMat(0xd55e00), dens: null, densKey: null, showDens: true });
  const resize = () => { const w = host.clientWidth, h = host.clientHeight; R.setSize(w, h, false); R.domElement.style.width = "100%"; R.domElement.style.height = "100%"; cam.aspect = w / h; cam.updateProjectionMatrix(); };
  new ResizeObserver(resize).observe(host); resize();
  const ray = new THREE.Raycaster(), v = new THREE.Vector2();
  R.domElement.addEventListener("pointermove", (ev) => {
    const b = R.domElement.getBoundingClientRect(); v.set(((ev.clientX - b.left) / b.width) * 2 - 1, -((ev.clientY - b.top) / b.height) * 2 + 1);
    ray.setFromCamera(v, cam);
    const hit = ray.intersectObjects([a1, a2, ...bonds, ...(M.showDens ? cloud.children : [])])[0];
    if (!hit) return hideTip();
    const i = S.r, D = S.D;
    if (hit.object.userData.sign) {
      const g = M.dens?.geometries?.[M.densKey];
      return showTip(ev, `<div class="h">${hit.object.userData.sign > 0 ? "Electrons gained" : "Electrons lost"} through correlation</div>` + row("Surface", `Δρ = ${hit.object.userData.sign > 0 ? "+" : "−"}${g.iso} e/bohr³`) + row("Electrons moved, whole molecule", fmt(g.moved_electrons, 3)) + row("Δρ", "exact FCI density minus Hartree-Fock density"));
    }
    if (hit.object === a1 || hit.object === a2) showTip(ev, `<div class="h">Nitrogen</div>` + row("Atomic number", 7) + row("Active electrons, both atoms", 10) + row("Basis", D.basis));
    else showTip(ev, `<div class="h">N–N bond, ${D.rs[i].toFixed(2)} Å</div>` + row("Hartree-Fock weight in FCI", D.hf_weight[i] == null ? "n/a" : pct(D.hf_weight[i])) + row("Correlation energy", `${fmt((D.exact.fci[i] - D.exact.hf[i]) * 1000, 1)} mHa`));
  });
  R.domElement.addEventListener("pointerleave", hideTip);
  const tick = () => {
    M.cur += (M.target - M.cur) * 0.12;
    const half = M.cur * 1.2; // scene units per Å
    a1.position.x = -half; a2.position.x = half;
    const w = S.D?.hf_weight?.[S.r];
    bondMat.opacity = w == null ? 0.85 : 0.25 + 0.7 * w; // bond drawn as strong as the HF weight (real data)
    bonds.forEach((b, k) => { b.scale.y = 2 * half; b.position.set(0, (k - 1) * 0.16, 0); });
    cloud.visible = M.showDens;
    ctl.update(); R.render(scene, cam); requestAnimationFrame(tick);
  };
  tick();
}

// ---------- correlation density (exact FCI 1-RDM minus HF), precomputed by scripts/export_density.py ----------
function surface(s, mat, sign, r) {
  const g = new THREE.BufferGeometry(), v = new Float32Array(s.v.length);
  for (let k = 0; k < s.v.length; k += 3) { v[k] = (s.v[k + 2] - r / 2) * 1.2; v[k + 1] = s.v[k + 1] * 1.2; v[k + 2] = s.v[k] * 1.2; }
  g.setAttribute("position", new THREE.BufferAttribute(v, 3));
  g.setIndex(s.f); g.computeVertexNormals();
  const m = new THREE.Mesh(g, mat); m.userData.sign = sign; return m;
}
function drawDensity() {
  if (!M.dens || !M.cloud) return;
  const i = M.dens.geometries.findIndex((g) => Math.abs(g.r - S.D.rs[S.r]) < 1e-6);
  if (i === M.densKey) return;
  M.densKey = i;
  M.cloud.children.forEach((c) => c.geometry.dispose()); M.cloud.clear();
  if (i < 0) return;
  const g = M.dens.geometries[i];
  if (g.plus) M.cloud.add(surface(g.plus, M.matPlus, 1, g.r));
  if (g.minus) M.cloud.add(surface(g.minus, M.matMinus, -1, g.r));
}

// ---------- readout ----------
function drawReadout() {
  const D = S.D, i = S.r, st = D.err[S.P];
  $("#mol-title").textContent = `N₂ at ${D.rs[i].toFixed(2)} Å`;
  const tag = $("#split-tag"); tag.textContent = D.held[i] ? "held out from training" : "training bond length"; tag.className = "tag" + (D.held[i] ? " held" : "");
  let h = `<tr><td>Exact energy (FCI)</td><td>${fmt(D.exact.fci[i], 5)} Ha</td></tr>`;
  h += `<tr><td>Hartree-Fock weight in FCI</td><td>${D.hf_weight[i] == null ? "n/a" : pct(D.hf_weight[i])}</td></tr>`;
  const dg = M.dens?.geometries?.find((g) => Math.abs(g.r - D.rs[i]) < 1e-6);
  if (dg) h += `<tr><td>Electrons moved by correlation</td><td>${fmt(dg.moved_electrons, 3)}</td></tr>`;
  h += `<tr><td>Plain SQD start, 40 strings</td><td>${fmt(D.sqd_start[S.P][i]?.mean)} mHa</td></tr>`;
  const rows = D.methods.filter((m) => S.shown.has(m.id) && st[m.id][i]).map((m) => [m, st[m.id][i]]).sort((a, b) => a[1].mean - b[1].mean);
  for (const [m, x] of rows) h += `<tr><td><span class="sw" style="background:${COLORS[m.id]}"></span>${m.label}</td><td class="${x.mean <= D.chem_acc_mha ? "ok" : ""}">${fmt(x.mean)} ± ${fmt(x.sd)} mHa</td></tr>`;
  $("#readout").innerHTML = h;
  M.target = D.rs[i];
}

// ---------- finding & tests ----------
function heldMean(P, mth) { const D = S.D, v = D.err[P][mth]; if (!v) return null; const xs = D.rs.map((_, i) => (D.held[i] && v[i] ? v[i].mean : null)).filter((x) => x != null); return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null; }
function drawFinding() {
  const D = S.D, P = S.P;
  const ms = D.methods.map((m) => [m, heldMean(P, m.id)]).filter((x) => x[1] != null).sort((a, b) => a[1] - b[1]);
  const anyAcc = D.methods.some((m) => D.err[P][m.id].some((x, i) => D.held[i] && x && x.mean <= D.chem_acc_mha));
  const noise = +P === 0 ? "without readout noise" : `at ${pct(+P)} readout noise`;
  $("#finding").innerHTML = `${noise[0].toUpperCase() + noise.slice(1)}, on the five held-out bond lengths with 80 strings per spin, the lowest mean error is <b>${ms[0][0].label}</b> at ${fmt(ms[0][1], 1)} mHa, then ${ms[1][0].label} at ${fmt(ms[1][1], 1)} mHa. Plain SQD is at ${fmt(heldMean(P, "more_shots"), 1)} mHa. ${anyAcc ? "Some settings reach" : "No method reaches"} chemical accuracy (1.6 mHa) at this budget.`;
}
function testTable(P, arms, rows) {
  const D = S.D;
  let h = `<table><thead><tr><th>Å</th>${arms.map((a) => `<th>${label(a)}</th>`).join("")}</tr></thead><tbody>`;
  for (const i of rows) {
    const v = arms.map((a) => D.err[P][a]?.[i]?.mean ?? null), best = Math.min(...v.filter((x) => x != null));
    h += `<tr><td>${D.rs[i].toFixed(2)}</td>${v.map((x) => `<td class="${x === best ? "best" : ""}">${fmt(x)}</td>`).join("")}</tr>`;
  }
  return h + "</tbody></table>";
}
function drawTests() {
  const D = S.D, P = noiseKeys().at(-1), held = D.rs.map((_, i) => i).filter((i) => D.held[i]);
  const has = (m) => D.methods.some((x) => x.id === m);
  const c = [];
  // Test 1
  {
    const arms = ["ritzrl", "more_shots", "random", "heuristic"].filter(has);
    const wins = held.filter((i) => arms.slice(1).every((a) => D.err[P].ritzrl[i].mean < D.err[P][a][i].mean)).length;
    const ok = wins >= 4;
    c.push(`<article class="panel test"><h3>Test 1: GRU generator, frozen</h3><span class="verdict ${ok ? "pass" : "fail"}">${ok ? "Passed" : "Failed"}: best on ${wins} of ${held.length}, needed 4</span>${testTable(P, arms, held)}<p>Mean error in mHa at 5% readout noise, 3 seeds (test 1 run), 80 strings per spin. The generator did not beat plain SQD consistently, so it is reported as failed.</p></article>`);
  }
  // Test 2
  {
    if (has("selector")) {
      const wins = held.filter((i) => ["pt2", "sci"].every((a) => D.err[P].selector[i].mean < D.err[P][a][i].mean)).length;
      const ok = wins >= 4;
      c.push(`<article class="panel test"><h3>Test 2: RitzRL selector, frozen</h3><span class="verdict ${ok ? "pass" : "fail"}">${ok ? "Passed" : "Not met"}: better than both baselines on ${wins} of ${held.length}, needed 4</span>${testTable(P, ["selector", "pt2", "sci", "more_shots"], held)}<p>Mean error in mHa at 5% readout noise, 80 strings per spin.</p></article>`);
    } else {
      c.push(`<article class="panel test"><h3>Test 2: RitzRL selector, frozen</h3><span class="verdict wait">Training on the five training bond lengths</span>${testTable(P, ["pt2", "sci", "more_shots"], held)}<p>The selector must have a lower mean error than both PT2 acquisition and classical selected CI on at least 4 of the 5 held-out bond lengths. These are the numbers it has to beat.</p></article>`);
    }
  }
  $("#test-cards").innerHTML = c.join("");
}

// ---------- state ----------
function setR(i) { S.r = Math.max(0, Math.min(S.D.rs.length - 1, i)); update(); }
function update() { syncControls(); drawPES(); drawErr(); drawRace(); drawReadout(); drawFinding(); drawDensity(); }

async function main() {
  const res = await fetch("data/results.json");
  if (!res.ok) throw new Error("results.json " + res.status);
  S.D = await res.json();
  const D = S.D;
  S.r = Math.max(0, D.rs.indexOf(1.75));
  S.P = noiseKeys().at(-1);
  D.methods.forEach((m) => m.id !== "random" && S.shown.add(m.id));
  buildControls(); initMol(); update(); drawTests();
  bindPES();
  const dr = await fetch("data/density_n2.json");
  if (dr.ok) { M.dens = await dr.json(); M.densKey = null; update(); }
  const dp = $("#dens-pill");
  if (dp) dp.onclick = () => { M.showDens = !M.showDens; dp.setAttribute("aria-pressed", M.showDens); };
}
main().catch((e) => { $("#finding").textContent = "The results file could not be loaded: " + e.message; console.error(e); });
