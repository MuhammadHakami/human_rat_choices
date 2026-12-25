// Pictures for the slides taken from the live page, so both show the same thing.  bun talk/shots.mjs http://127.0.0.1:8796/ talk/build
import { spawn } from "node:child_process"; import { writeFileSync, mkdtempSync } from "node:fs"; import { tmpdir } from "node:os";
const [url, out] = process.argv.slice(2), port = 9378, sleep = ms => new Promise(r => setTimeout(r, ms));
const c = spawn("google-chrome-stable", ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(tmpdir() + "/cdp")}`, "about:blank"], { stdio: "ignore" }); let ws, id = 0; const P = new Map();
const send = (m, p = {}) => new Promise(r => { const i = ++id; P.set(i, r); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
for (let k = 0; k < 40 && !ws; k++) { try { const p = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(x => x.type === "page"); ws = new WebSocket(p.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r); } catch { ws = null; await sleep(250); } }
ws.onmessage = m => { const d = JSON.parse(m.data); if (P.has(d.id)) P.get(d.id)(d.result); };
const ev = async e => (await send("Runtime.evaluate", { expression: e, returnByValue: true })).result.value;
await send("Emulation.setDeviceMetricsOverride", { width: 1400, height: 1000, deviceScaleFactor: 4, mobile: false }); await send("Page.navigate", { url }); await sleep(8000);
const grab = async (sel, name) => { await ev(`document.querySelector(${JSON.stringify(sel)})?.scrollIntoView({block:"center"})`); await sleep(900); const b = await ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)});if(!e)return null;const r=e.getBoundingClientRect();return{x:r.x+scrollX,y:r.y+scrollY,width:r.width,height:r.height}})()`); if (!b) return console.log("missing", sel); const r = await send("Page.captureScreenshot", { format: "png", clip: { ...b, scale: 1 }, captureBeyondViewport: true }); writeFileSync(`${out}/${name}.png`, Buffer.from(r.data, "base64")); };
await ev(`document.getElementById("haze")?.remove()`); await grab("#bio-ladder", "warm"); await sleep(1500);
for (let k = 1; k <= 5; k++) await grab(`#bio-ladder > :nth-child(${k}) .blp svg`, `part${k}`);
for (let r = 1; r <= 2; r++) for (let g = 2; g <= 9; g++) await grab(`#life-rooms .lfrow:nth-child(${r}) > :nth-child(${g}) canvas`, `life${r}_${g - 1}`);
c.kill(); process.exit(0);
