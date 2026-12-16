// Thinking section in headless Chrome: four lanes read live, episodes loop, interventions apply, the four-level evidence draws, no page errors.
//   bun tools/serve.ts site 8792 &  bun site/test/platonic_browser.mjs http://127.0.0.1:8792/ OUT_DIR [WIDTH]
import { spawn } from "node:child_process";
import { writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
const [url, out = ".", width = "1400"] = process.argv.slice(2), port = 9335, sleep = ms => new Promise(r => setTimeout(r, ms));
const chrome = spawn("google-chrome-stable", ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(tmpdir() + "/cdp")}`, `--window-size=${width},1100`, "about:blank"], { stdio: "ignore" });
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
  await ev(`document.querySelector('#platonic').scrollIntoView()`); await sleep(1500);
  const st = `(() => { const t = window.__arenas.thinking; return { lanes: t.lanes?.length, steps: Object.values(t.tally).map(x => x.move[1]), cap: document.querySelector('#pl-cap').textContent,
    said: document.querySelectorAll('#pl-lanes .plsay span').length, cells: document.querySelectorAll('#lv-matrix rect').length, steer: document.querySelectorAll('#lv-steer rect').length, time: document.querySelectorAll('#lv-time rect').length, over: document.documentElement.scrollWidth - innerWidth } })()`;
  const s0 = await ev(st); await ev(`document.querySelector('#pl-cap').scrollIntoView()`); await sleep(400); await shot(`pl_1_${width}`); await sleep(20000);
  const s1 = await ev(st); await shot(`pl_2_${width}`);
  await ev(`document.querySelector('#lv-matrix').scrollIntoView()`); await sleep(500); await shot(`pl_3_${width}`);
  await ev(`document.querySelector('#lv-steer').scrollIntoView()`); await sleep(500); await shot(`pl_4_${width}`);
  await ev(`document.querySelector('#pl-int button:nth-child(5)').click()`); await sleep(3000);
  const L4 = await ev(`window.__arenas.thinking.lanes.map(l => !!l.ag.P.hook)`);
  await ev(`document.querySelector('#pl-int button:nth-child(6)').click()`); await sleep(3000);
  const mem = await ev(`(() => { const l = window.__arenas.thinking.lanes[0]; return [l.ag.L.hippo.k, l.ag.P.hook === null]; })()`);
  await ev(`(() => { const c = document.querySelector('#pl-lanes .pllane .plsq'), r = c.getBoundingClientRect(), w = window.__arenas.thinking.lanes[0].env.walk; let k = 0; for (; k < 100 && !w[Math.floor(k / 10)][k % 10]; k++);
    c.dispatchEvent(new MouseEvent('click', { clientX: r.left + (k % 10 + .5) * r.width / 10, clientY: r.top + (Math.floor(k / 10) + .5) * r.height / 10 })); })()`); await sleep(2500);
  const edit = await ev(`(() => { const G = window.__arenas.thinking.lanes[0].ag.L.hippo.G, G0 = window.__arenas.thinking.lanes[0].ag.L.hippo.G0; return G.some((g, i) => Math.abs(g - G0[i]) > 1e-9); })()`);
  await ev(`document.querySelector('#pl-cap').scrollIntoView()`); await sleep(400); await shot(`pl_5_${width}`); const s2 = await ev(st);
  console.log("erase L4 hooks", L4, "memory off [kappa, no hook]", mem, "memory moved", edit);
  console.log("start", JSON.stringify(s0)); console.log("after 20 s", JSON.stringify(s1)); console.log("errors", errors);
  ok = s0.lanes === 4 && s1.steps.every((n, j) => n > s0.steps[j]) && s1.cap !== s0.cap && s1.cells === 20 + 4 * 4 * 2 + 1 && s1.steer > 0 && s1.time === 8 && s0.said + s1.said > 0 && s1.over <= 0 && L4.every(Boolean) && mem[0] === 0 && mem[1] && edit && s2.lanes === 4 && s2.over <= 0 && !errors.length;
  console.log(ok ? "thinking section live ok" : "FAIL");
} finally { chrome.kill(); process.exit(ok ? 0 : 1); }
