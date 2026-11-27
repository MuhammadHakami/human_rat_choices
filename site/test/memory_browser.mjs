// Memory section in headless Chrome: both lanes decide live, episodes loop, no page errors.
//   python -m http.server -d site 8792 &  node site/test/memory_browser.mjs http://127.0.0.1:8792/ OUT_DIR
import { spawn } from "node:child_process";
import { writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
const [url, out = "."] = process.argv.slice(2), port = 9334, sleep = ms => new Promise(r => setTimeout(r, ms));
const chrome = spawn("google-chrome-stable", ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(tmpdir() + "/cdp")}`, "--window-size=1400,1100", "about:blank"], { stdio: "ignore" });
let ws, id = 0; const pending = new Map(), errors = [];
const send = (method, params = {}) => new Promise(r => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async expr => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
const shot = async name => { const r = await send("Page.captureScreenshot", { format: "png" }); writeFileSync(`${out}/${name}.png`, Buffer.from(r.result.data, "base64")); };
let ok = false;
try {
  for (let k = 0; k < 40 && !ws; k++) { try { const p = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(x => x.type === "page"); if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r); break; } } catch {} await sleep(250); }
  ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)({ result: d.result }); pending.delete(d.id); }
    if (d.method === "Runtime.exceptionThrown") errors.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text);
    if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") errors.push(d.params.args.map(a => a.value ?? a.description).join(" ")); };
  await send("Runtime.enable"); await send("Page.enable"); await send("Page.navigate", { url }); await sleep(6000);
  await ev(`document.querySelector('#memory').scrollIntoView()`); await sleep(1500);
  const s0 = await ev(`(() => { const m = window.__arenas.memory; return { lanes: m.lanes?.length, moves: m.lanes?.map(l => l.log.length), cap: document.querySelector('#mem-cap').textContent } })()`);
  await shot("mem_1"); await sleep(20000);
  const s1 = await ev(`(() => { const m = window.__arenas.memory; return { moves: m.lanes.map(l => l.log.length), tally: m.tally, cap: document.querySelector('#mem-cap').textContent, slots: document.querySelectorAll('#mem-lanes .slot').length, bars: document.querySelectorAll('#mem-chart rect').length } })()`);
  await ev(`document.querySelector('#mem-lanes').scrollIntoView()`); await sleep(500); await shot("mem_2");
  await ev(`document.querySelector('#mem-chart').scrollIntoView()`); await sleep(500); await shot("mem_3");
  console.log("start", JSON.stringify(s0)); console.log("after 20 s", JSON.stringify(s1)); console.log("errors", errors);
  const played = s1.tally.ours[1] + s1.tally.cmm[1] > 0 || s1.moves.some((n, j) => n > s0.moves[j]);
  ok = s0.lanes === 2 && played && s1.cap !== s0.cap && s1.slots > 0 && s1.bars >= 9 && !errors.length;
  console.log(ok ? "memory section live ok" : "FAIL");
} finally { chrome.kill(); process.exit(ok ? 0 : 1); }
