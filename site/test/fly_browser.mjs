// Fly section in headless Chrome: the recorded episode plays, every panel draws in step with the video, a second example loads,
// the measured bars draw, no page errors.
//   bun tools/serve.ts site 8792 &  bun site/test/fly_browser.mjs http://127.0.0.1:8792/ OUT_DIR [WIDTH]
import { spawn } from "node:child_process";
import { writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
const [url, out = ".", width = "1400"] = process.argv.slice(2), port = 9336, sleep = ms => new Promise(r => setTimeout(r, ms));
const chrome = spawn("google-chrome-stable", ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(tmpdir() + "/cdp")}`, `--window-size=${width},1100`, "--autoplay-policy=no-user-gesture-required", "about:blank"], { stdio: "ignore" });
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
  await ev(`document.querySelector('#fly').scrollIntoView()`); await sleep(4000);
  const st = `(() => { const t = window.__arenas.fly, px = id => { const c = document.querySelector(id), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) n += d[i] + d[i + 1] + d[i + 2] > 0; return n; };
    return { ex: t.example?.id, frame: t.frame, time: t.video.currentTime, ready: t.video.readyState, eyes: px('#fly-eyes'), zoom: px('#fly-zoom'), over: px('#fly-over'), arc: px('#fly-arc'), mb: px('#fly-mb'), strip: px('#fly-time'),
      bars: ['#fly-chart', '#fly-chart3'].map(q => document.querySelectorAll(q + ' rect').length), llm: document.querySelectorAll('#fly-llm .llmrow').length, n: document.querySelectorAll('#fly-controls > .seg button').length, wide: document.documentElement.scrollWidth - innerWidth } })()`;
  const s0 = await ev(st); await shot(`fly_1_${width}`); await sleep(6000); const s1 = await ev(st);
  await ev(`document.querySelector('#fly-eyes').scrollIntoView()`); await sleep(500); await shot(`fly_2_${width}`);
  await ev(`document.querySelector('#fly-chart').scrollIntoView()`); await sleep(500); await shot(`fly_3_${width}`);
  await ev(`document.querySelectorAll('#fly-controls > .seg button')[1]?.click()`); await sleep(5000); const s2 = await ev(st);
  await ev(`document.querySelector('#fly-stage').scrollIntoView()`); await sleep(500); await shot(`fly_4_${width}`);
  console.log("start", JSON.stringify(s0)); console.log("after 6 s", JSON.stringify(s1)); console.log("second example", JSON.stringify(s2)); console.log("errors", errors);
  ok = s1.time !== s0.time && s1.frame >= 0 && s1.eyes > 1000 && s1.zoom > 1000 && s1.over > 1000 && s1.arc > 1000 && s1.mb > 100 && s1.strip > 100 && s1.bars.every(n => n >= 3) && s1.llm === 3 && s1.wide <= 0
    && (s0.n < 2 || s2.ex !== s0.ex) && s2.frame >= 0 && !errors.length;
  console.log(ok ? "fly section live ok" : "FAIL");
} finally { chrome.kill(); process.exit(ok ? 0 : 1); }
