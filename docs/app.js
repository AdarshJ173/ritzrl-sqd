import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const NOISE_LABEL = ["0%", "2%", "5%"];
const CHEM_ACC = 1.6;
const METHODS = [
  { key: "ccsd", name: "Classical CCSD", color: "#b7791f", tip: "Gold-standard classical method. Works near equilibrium, but gives wrong (even unphysical) energies once the bond breaks." },
  { key: "vqe", name: "VQE (noise model)", color: "#8a5bb0", tip: "Variational quantum eigensolver at its CCSD-initialised start, with hardware noise as a global depolarizing model. Noise pushes it far from the answer." },
  { key: "more_shots", name: "Plain SQD", color: "#2c5fa8", tip: "Standard sample-based quantum diagonalization: keep the configurations the noisy quantum circuit measured most often." },
  { key: "heuristic", name: "Classical guess", color: "#7a7670", tip: "A strong classical shortcut: add the configurations most likely under the current orbital occupations. The baseline our generator must beat." },
  { key: "ritzrl", name: "RitzRL-SQD (ours)", color: "#0f7b55", tip: "Our generator, trained with the energy drop as reward, used frozen. On unseen bond lengths it has never been trained there." },
];

const $ = (id) => document.getElementById(id);
const tip = $("tip");
function showTip(html, x, y) { tip.innerHTML = html; tip.style.opacity = 1; tip.style.left = Math.min(x + 14, innerWidth - 340) + "px"; tip.style.top = (y + 14) + "px"; }
function hideTip() { tip.style.opacity = 0; }
document.addEventListener("mousemove", (e) => {
  const el = e.target.closest("[data-tip]");
  if (el && !e.target.closest("svg [data-t]")) showTip(el.dataset.tip, e.clientX, e.clientY);
  else if (!e.target.closest("svg [data-t]") && !e.target.closest("#mol canvas")) hideTip();
});

const A = await (await fetch("data/atlas.json")).json();
const NP = A.noise.length;
let ri = 6, pi = Math.min(2, NP - 1);

// ---------------- 3D molecule ----------------
const host = $("mol");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(35, 1, 0.1, 100);
cam.position.set(0, 1.6, 7.5);
const ctl = new OrbitControls(cam, renderer.domElement);
ctl.enableDamping = true; ctl.dampingFactor = 0.08; ctl.minDistance = 4; ctl.maxDistance = 14;
scene.add(new THREE.HemisphereLight(0xffffff, 0xd8d2c4, 1.1));
const dl = new THREE.DirectionalLight(0xffffff, 1.4); dl.position.set(3, 5, 4); scene.add(dl);
const atomMat = new THREE.MeshStandardMaterial({ color: 0x2b3a67, roughness: 0.35, metalness: 0.1 });
const atoms = [0, 1].map(() => { const m = new THREE.Mesh(new THREE.SphereGeometry(0.42, 48, 32), atomMat); m.userData.kind = "atom"; scene.add(m); return m; });
const bondMat = new THREE.MeshStandardMaterial({ color: 0x9a978f, roughness: 0.6 });
const bonds = [-0.12, 0, 0.12].map((dy) => { const m = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 1, 16), bondMat); m.rotation.z = Math.PI / 2; m.position.y = dy; m.userData.kind = "bond"; scene.add(m); return m; });
const cloudMat = new THREE.MeshStandardMaterial({ color: 0x0f7b55, transparent: true, opacity: 0.18, roughness: 1, depthWrite: false });
const cloud = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 32), cloudMat); cloud.userData.kind = "cloud"; scene.add(cloud);
function resize() { const w = host.clientWidth, h = host.clientHeight; renderer.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); }
addEventListener("resize", resize); resize();
let targetR = A.rs[ri];
let curR = targetR;
function layoutMol(r) {
  const s = r * 1.25;
  atoms[0].position.x = -s / 2; atoms[1].position.x = s / 2;
  const broken = Math.min(1, Math.max(0, (r - 1.1) / 1.3));
  bonds.forEach((b, i) => { b.scale.y = s - 0.8; b.visible = !(i !== 1 && broken > 0.55) && broken < 0.95; });
  bondMat.opacity = 1 - broken * 0.7; bondMat.transparent = true;
  cloud.scale.set(s / 2 + 0.7, 0.75, 0.75);
}
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
renderer.domElement.addEventListener("mousemove", (e) => {
  const rect = renderer.domElement.getBoundingClientRect();
  mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1; mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  ray.setFromCamera(mouse, cam);
  const hit = ray.intersectObjects([...atoms, ...bonds, cloud])[0];
  if (!hit) { hideTip(); return; }
  const r = A.rs[ri], k = hit.object.userData.kind;
  const corr = A.correlation[ri];
  if (k === "atom") showTip(`<b>Nitrogen atom</b><br>7 electrons; 10 valence electrons of the molecule are treated exactly in 12 orbitals.`, e.clientX, e.clientY);
  else if (k === "bond") showTip(`<b>N–N triple bond, ${r.toFixed(2)} Å</b><br>${r < 1.4 ? "Near equilibrium (1.10 Å): one electron arrangement dominates, classical methods are fine." : "Breaking zone: electrons are splitting between the atoms and many arrangements matter at once. Classical CCSD fails here."}`, e.clientX, e.clientY);
  else showTip(`<b>Electron correlation</b><br>Weight outside the Hartree-Fock arrangement: <b>${(corr * 100).toFixed(1)}%</b> (from exact FCI). The cloud grows as the bond breaks and the problem gets harder.`, e.clientX, e.clientY);
});
renderer.domElement.addEventListener("mouseleave", hideTip);
(function loop() { curR += (targetR - curR) * 0.12; layoutMol(curR); cloudMat.opacity = 0.08 + 0.45 * A.correlation[ri]; ctl.update(); renderer.render(scene, cam); requestAnimationFrame(loop); })();

// ---------------- helpers ----------------
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs = {}, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function svgIn(id, h) { const box = $(id); box.innerHTML = ""; const w = box.clientWidth; const s = el("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}` }, box); return [s, w]; }
function attachTips(svg) {
  svg.addEventListener("mousemove", (e) => { const t = e.target.closest("[data-t]"); if (t) showTip(t.dataset.t, e.clientX, e.clientY); else hideTip(); });
  svg.addEventListener("mouseleave", hideTip);
}
const fmt = (x) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2));

function errOf(key, i, p) {
  const P = String(A.noise[p]);
  if (key === "ccsd") return A.exact.ccsd[i] == null ? null : (A.exact.ccsd[i] - A.exact.fci[i]) * 1000;
  if (key === "vqe") return (A.vqe[P][i] - A.exact.fci[i]) * 1000;
  return A.err[P][key][i];
}

// ---------------- race (bar chart) ----------------
function drawRace() {
  const [s, w] = svgIn("race", 290);
  const L = 150, R = w - 60, top = 10, rowH = 52;
  const lo = Math.log10(0.1), hi = Math.log10(20000);
  const X = (v) => L + ((Math.log10(Math.max(Math.abs(v), 0.1)) - lo) / (hi - lo)) * (R - L);
  el("rect", { x: L, y: 0, width: X(CHEM_ACC) - L, height: rowH * METHODS.length + 8, fill: "#dff1e8", "data-t": "<b>Chemical accuracy</b><br>Errors under 1.6 mHa (about 1 kcal/mol) are good enough to rank drug candidates and reaction barriers." }, s);
  [0.1, 1, 10, 100, 1000, 10000].forEach((v) => { el("line", { x1: X(v), x2: X(v), y1: 0, y2: rowH * METHODS.length + 8, stroke: "#e4e0d7" }, s); el("text", { x: X(v), y: rowH * METHODS.length + 24, "text-anchor": "middle" }, s).textContent = v; });
  METHODS.forEach((m, k) => {
    const y = top + k * rowH;
    const v = errOf(m.key, ri, pi);
    el("text", { x: 0, y: y + 20, class: "lbl", "data-t": `<b>${m.name}</b><br>${m.tip}` }, s).textContent = m.name;
    if (v == null) { el("text", { x: L + 4, y: y + 20 }, s).textContent = "did not converge"; return; }
    const neg = v < 0;
    el("rect", { x: L, y: y + 6, width: Math.max(2, X(v) - L), height: 22, fill: m.color, opacity: m.key === "ritzrl" ? 1 : 0.75, "data-t": `<b>${m.name}: ${fmt(Math.abs(v))} mHa ${neg ? "BELOW" : "above"} exact</b><br>${neg ? "Below the exact energy is physically impossible for a true variational method: CCSD is not variational and breaks down here." : Math.abs(v) < CHEM_ACC ? "Inside chemical accuracy." : (Math.abs(v) / CHEM_ACC).toFixed(1) + "× the chemical-accuracy limit."}` }, s);
    el("text", { x: X(v) + 6, y: y + 22, class: "lbl" }, s).textContent = (neg ? "−" : "") + fmt(Math.abs(v));
  });
}

// ---------------- PES curve ----------------
function drawPES() {
  const [s, w] = svgIn("pes", 300);
  const L = 70, R = w - 170, T = 12, B = 260;
  const rs = A.rs, P = String(A.noise[pi]);
  const series = [
    { name: "Exact FCI", c: "#151515", v: A.exact.fci, dash: "4 3", tip: "Exact answer in this active space (full configuration interaction over all 627,264 determinants)." },
    { name: "Hartree-Fock", c: "#c9c4b8", v: A.exact.hf, tip: "Mean-field starting point. Badly wrong once the bond stretches." },
    { name: "Classical CCSD", c: METHODS[0].color, v: A.exact.ccsd, tip: METHODS[0].tip },
    { name: "Plain SQD", c: METHODS[2].color, v: rs.map((_, i) => A.exact.fci[i] + A.err[P].more_shots[i] / 1000), tip: METHODS[2].tip },
    { name: "RitzRL-SQD", c: METHODS[4].color, v: rs.map((_, i) => A.exact.fci[i] + A.err[P].ritzrl[i] / 1000), tip: METHODS[4].tip },
  ];
  const all = series.flatMap((d) => d.v.filter((x) => x != null));
  const ymin = Math.min(...all) - 0.01, ymax = Math.min(Math.max(...all), Math.min(...A.exact.fci) + 0.75);
  const X = (r) => L + ((r - rs[0]) / (rs.at(-1) - rs[0])) * (R - L);
  const Y = (e) => T + ((ymax - Math.min(e, ymax)) / (ymax - ymin)) * (B - T);
  rs.forEach((r, i) => {
    el("rect", { x: X(r) - 7, y: T, width: 14, height: B - T, fill: A.seen[i] ? "transparent" : "#dff1e8", opacity: 0.7, "data-t": A.seen[i] ? `<b>${r} Å: training bond length</b>` : `<b>${r} Å: never seen in training</b><br>The generator runs here frozen, with no retraining.` }, s);
    el("text", { x: X(r), y: B + 18, "text-anchor": "middle" }, s).textContent = r;
  });
  el("line", { x1: X(rs[ri]), x2: X(rs[ri]), y1: T, y2: B, stroke: "#151515", "stroke-width": 1 }, s);
  for (let k = 0; k <= 4; k++) { const e = ymin + ((ymax - ymin) * k) / 4; el("text", { x: L - 8, y: Y(e) + 4, "text-anchor": "end" }, s).textContent = e.toFixed(2); }
  el("text", { x: (L + R) / 2, y: B + 36, "text-anchor": "middle" }, s).textContent = "N–N distance (Å) · green columns = unseen in training";
  series.forEach((d, k) => {
    const pts = d.v.map((e, i) => (e == null ? null : [X(rs[i]), Y(e)])).filter(Boolean);
    el("path", { d: "M" + pts.map((p) => p.join(",")).join("L"), fill: "none", stroke: d.c, "stroke-width": d.name === "RitzRL-SQD" ? 2.6 : 1.6, "stroke-dasharray": d.dash || "" }, s);
    pts.forEach((p, i) => el("circle", { cx: p[0], cy: p[1], r: 3.2, fill: d.c, "data-t": `<b>${d.name}</b> at ${rs[i]} Å<br>${d.v[i].toFixed(5)} Ha` }, s));
    el("line", { x1: R + 20, x2: R + 40, y1: T + 10 + k * 20, y2: T + 10 + k * 20, stroke: d.c, "stroke-width": 2, "stroke-dasharray": d.dash || "" }, s);
    el("text", { x: R + 46, y: T + 14 + k * 20, class: "lbl", "data-t": `<b>${d.name}</b><br>${d.tip}` }, s).textContent = d.name;
  });
}

// ---------------- constellation ----------------
function drawConst() {
  const [s, w] = svgIn("const", 250);
  const P = String(A.noise[pi]);
  const C = A.constellation[P][ri];
  $("const-lab").textContent = `${A.rs[ri]} Å · noise ${NOISE_LABEL[pi]}`;
  const ranks = A.strings.rank, maxRank = Math.max(...ranks);
  const cols = {}; const counts = Array(maxRank + 1).fill(0);
  ranks.forEach((k) => counts[k]++);
  const colW = (w - 40) / (maxRank + 1);
  const src = {}; C.forEach((c) => (src[c.s] = c));
  const seenIdx = Array(maxRank + 1).fill(0);
  A.strings.ints.forEach((sv, i) => {
    const k = ranks[i]; const j = seenIdx[k]++;
    const perCol = Math.ceil(Math.sqrt(counts[k] * 1.4));
    const cx = 20 + k * colW + ((j % perCol) + 0.5) * Math.min(9, (colW - 6) / perCol);
    const cy = 30 + Math.floor(j / perCol) * 9;
    const c = src[sv];
    const fill = !c ? "#e2ded5" : c.src === "sqd" ? "#2c5fa8" : c.src === "ritzrl" ? "#0f7b55" : c.src === "heuristic" ? "#b9b4a9" : "#e2ded5";
    const bits = sv.toString(2).padStart(12, "0").split("").reverse().join("");
    const label = !c ? "Not in any subspace" : c.src === "sqd" ? "Kept by plain SQD from the noisy quantum samples" : c.src === "ritzrl" ? `<b>Added by RitzRL-SQD</b> in round ${c.round}; that round lowered the energy by <b>${c.drop.toFixed(2)} mHa</b>` : `Added by the classical guess in round ${c.round}`;
    el("circle", { cx, cy, r: c && c.src !== "heuristic" ? 3.6 : 2.6, fill, stroke: c && c.both ? "#151515" : "none", "data-t": `<b>${bits}</b> (orbital 1 → 12)<br>${k} electron${k === 1 ? "" : "s"} moved from Hartree-Fock<br>${label}${c && c.both ? "<br>Also picked by the classical guess." : ""}` }, s);
  });
  for (let k = 0; k <= maxRank; k++) el("text", { x: 20 + k * colW + 4, y: 16 }, s).textContent = `${k}-fold`;
  [["#2c5fa8", "plain SQD (start)"], ["#0f7b55", "added by RitzRL"], ["#b9b4a9", "added by classical guess"]].forEach(([c, t], k) => {
    el("circle", { cx: w - 210, cy: 196 + k * 16, r: 4, fill: c }, s); el("text", { x: w - 200, y: 200 + k * 16 }, s).textContent = t;
  });
}

// ---------------- verdict ----------------
function drawVerdict() {
  const V = A.verdict;
  let h = `<p class="head ${V.pass ? "win" : "lose"}">${V.headline}</p><table><tr><th>Held-out bond length, noise 5%</th>`;
  V.methods.forEach((m) => (h += `<th>${m}</th>`)); h += "<th>Generator best?</th></tr>";
  V.rows.forEach((row) => { h += `<tr><td>${row.r} Å</td>`; row.err.forEach((e, k) => (h += `<td class="mono ${k === row.best ? "win" : ""}">${e.toFixed(2)}</td>`)); h += `<td class="${row.gen_best ? "win" : "lose"}">${row.gen_best ? "yes" : "no"}</td></tr>`; });
  h += `</table><p class="note">${V.note}</p>`;
  $("verdict").innerHTML = h;
}

// ---------------- state ----------------
function story() {
  const r = A.rs[ri], P = String(A.noise[pi]);
  const g = A.err[P].ritzrl[ri], sq = A.err[P].more_shots[ri], cc = errOf("ccsd", ri, pi);
  let t = `At ${r} Å with ${NOISE_LABEL[pi]} noise, RitzRL-SQD is ${fmt(g)} mHa from exact; plain SQD is ${fmt(sq)} mHa.`;
  if (cc != null && cc < 0) t += ` CCSD lands ${fmt(-cc)} mHa below the exact energy, which is physically impossible.`;
  if (!A.seen[ri]) t += " This bond length was never used in training.";
  $("story").textContent = t;
}
function update() {
  $("r").value = ri; $("p").value = pi; targetR = A.rs[ri];
  $("r-val").textContent = A.rs[ri].toFixed(2) + " Å"; $("p-val").textContent = NOISE_LABEL[pi];
  const b = $("seen-badge"); b.textContent = A.seen[ri] ? "training" : "unseen"; b.className = "badge " + (A.seen[ri] ? "seen" : "unseen");
  $("mol-label").textContent = `N₂ · cc-pVDZ · 10e in 12 orbitals`;
  drawRace(); drawPES(); drawConst(); story();
}
$("r").max = A.rs.length - 1; $("p").max = NP - 1;
$("r").addEventListener("input", (e) => { ri = +e.target.value; update(); });
$("p").addEventListener("input", (e) => { pi = +e.target.value; update(); });
addEventListener("resize", () => update());
["race", "pes", "const"].forEach((id) => attachTips($(id)));

// ---------------- 30-second proof ----------------
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
$("proof").addEventListener("click", async () => {
  const btn = $("proof"); btn.disabled = true;
  const steps = [
    ["1 · Pull the bond apart until classical math breaks", A.rs.length - 2, 0],
    ["2 · Turn up the quantum noise", A.rs.length - 2, NP - 1],
    ["3 · Compare on a bond length the generator never saw", A.seen.lastIndexOf(false), NP - 1],
  ];
  for (const [label, r, p] of steps) {
    btn.textContent = label;
    while (ri !== r) { ri += Math.sign(r - ri); update(); await sleep(420); }
    while (pi !== p) { pi += Math.sign(p - pi); update(); await sleep(600); }
    await sleep(4200);
  }
  btn.textContent = "▶ 30-second proof"; btn.disabled = false;
});

$("verdict") && drawVerdict();
update();
