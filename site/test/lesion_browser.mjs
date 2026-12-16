// Medicine section in headless Chrome: the slider reruns the 90 trials and matches the records, desktop and phone, no page errors.
//   bun tools/serve.ts site 8792 &  bun site/test/lesion_browser.mjs http://127.0.0.1:8792/ OUT_DIR
import { spawn } from "node:child_process";
import { writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
const [url, out = "."] = process.argv.slice(2), port = 9334, sleep = ms => new Promise(r => setTimeout(r, ms));
const chrome = spawn("google-chrome-stable", ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(tmpdir() + "/cdp")}`, "--window-size=1400,1100", "about:blank"], { stdio: "ignore" });
let ws, id = 0; const pending = new Map(), errors = [];
const send = (method, params = {}) => new Promise(r => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async expr => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
const shot = async name => { const r = await send("Page.captureScreenshot", { format: "png" }); writeFileSync(`${out}/${name}.png`, Buffer.from(r.result.data, "base64")); };
let ok = false; const good = [];
try {
  for (let k = 0; k < 40 && !ws; k++) { try { const p = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(x => x.type === "page"); if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r); break; } } catch {} await sleep(250); }
  ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)({ result: d.result }); pending.delete(d.id); }
    if (d.method === "Runtime.exceptionThrown") errors.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text);
    if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") errors.push(d.params.args.map(a => a.value ?? a.description).join(" ")); };
  await send("Runtime.enable"); await send("Page.enable"); await send("Page.navigate", { url }); await sleep(6000);
  for (const [w, hgt, nm] of [[1400, 1100, "desk"], [390, 844, "phone"]]) {
    await send("Emulation.setDeviceMetricsOverride", { width: w, height: hgt, deviceScaleFactor: 1, mobile: w < 500 }); await ev(`document.querySelector('#medicine').scrollIntoView()`); await sleep(2500);
    const go = async v => { await ev(`(() => { const s = document.querySelector('#md-share'); s.value = ${v}; s.oninput(); })()`); await sleep(1500); return ev(`[document.querySelector('#md-goals').textContent, document.querySelector('#md-back').textContent, document.querySelector('#md-pct').textContent, document.documentElement.scrollWidth <= innerWidth].join("|")`); };
    const r = [await go(0), await go(20), await go(40)]; await shot(`med_${nm}_1`); await ev(`document.querySelector('.mdcards').scrollIntoView({ block: "center" })`); await sleep(500); await shot(`med_${nm}_2`);
    console.log(nm, r); good.push(r[0].startsWith("90 of 90"), r[1].startsWith("76 of 90"), r[2].startsWith("23 of 90"), r.every(x => x.endsWith("true")));
  }
  await ev(`[...document.querySelectorAll('#md-part button')][1].click()`); await sleep(1500); good.push((await ev(`document.querySelector('#md-goals').textContent`)) !== "23 of 90");
  console.log("errors", errors); ok = good.every(Boolean) && !errors.length; console.log(ok ? "medicine section live ok" : "FAIL", good);
} finally { chrome.kill(); process.exit(ok ? 0 : 1); }
