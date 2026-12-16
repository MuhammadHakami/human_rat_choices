// Local static server for the page (bun): bun tools/serve.ts [DIR=_site] [PORT=8000]
const [dir = "_site", port = "8000"] = Bun.argv.slice(2);
Bun.serve({ port: +port, hostname: "127.0.0.1", async fetch(req) {
  let p = decodeURIComponent(new URL(req.url).pathname); if (p.endsWith("/")) p += "index.html";
  if (p.includes("..")) return new Response("bad path", { status: 400 });
  const f = Bun.file(`${dir}${p}`); return (await f.exists()) ? new Response(f) : new Response("not found", { status: 404 });
} });
console.log(`serving ${dir} at http://127.0.0.1:${port}/`);
