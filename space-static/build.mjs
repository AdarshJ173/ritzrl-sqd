// Static Space build: fetch the public GitHub repo and copy docs/ into dist/.
// Node standard library only (fetch, zlib, fs); no npm dependencies.
import { gunzipSync } from "node:zlib";
import { mkdirSync, writeFileSync, existsSync } from "node:fs";
import { dirname, join, normalize } from "node:path";

const repo = process.env.REPO || "AdarshJ173/ritzrl-sqd";
const ref = process.env.REF || "main";
const res = await fetch(`https://codeload.github.com/${repo}/tar.gz/${ref}`);
if (!res.ok) throw new Error(`download failed: ${res.status}`);
const tar = gunzipSync(Buffer.from(await res.arrayBuffer()));

const str = (b, o, n) => b.subarray(o, o + n).toString("utf8").replace(/\0.*$/s, "");
let off = 0, files = 0, longName = null;
while (off + 512 <= tar.length) {
  const h = tar.subarray(off, off + 512);
  if (h.every((x) => x === 0)) break;
  let name = longName ?? ((str(h, 345, 155) ? str(h, 345, 155) + "/" : "") + str(h, 0, 100));
  longName = null;
  const size = parseInt(str(h, 124, 12).trim() || "0", 8);
  const type = String.fromCharCode(h[156]);
  const body = tar.subarray(off + 512, off + 512 + size);
  off += 512 + Math.ceil(size / 512) * 512;
  if (type === "L") { longName = body.toString("utf8").replace(/\0.*$/s, ""); continue; }
  if (type === "x" || type === "g") {
    const m = body.toString("utf8").match(/\d+ path=([^\n]+)\n/);
    if (m && type === "x") longName = m[1];
    continue;
  }
  if (type !== "0" && type !== "\0") continue;
  const parts = name.split("/").slice(1);
  if (parts[0] !== "docs" || parts.length < 2 || parts.includes("..")) continue;
  const dest = normalize(join("dist", ...parts.slice(1)));
  if (!dest.startsWith("dist")) continue;
  mkdirSync(dirname(dest), { recursive: true });
  writeFileSync(dest, body);
  files++;
}
if (!existsSync("dist/index.html")) throw new Error("dist/index.html missing");
console.log(`copied ${files} files from ${repo}@${ref} docs/ into dist/`);
