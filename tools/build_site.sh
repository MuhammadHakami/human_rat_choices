#!/usr/bin/env bash
# Assemble the GitHub Pages site in _site/ with bun (used by .github/workflows/pages.yml, and for a local preview:
#   bash tools/build_site.sh && bun tools/serve.ts _site 8000). Scripts are bundled and minified, the stylesheet minified.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _site && cp -r site _site && rm -rf _site/test _site/js
bun build site/js/app.js site/js/rates.js site/js/worker.js --outdir _site/js --minify --splitting --format esm --target browser \
  --entry-naming "[name].js" --chunk-naming "chunk-[hash].js" >/dev/null      # workers keep their names: new URL("./rates.js", import.meta.url)
bun build site/css/style.css --outdir _site/css --minify >/dev/null
mkdir -p _site/paper && cp paper/wacv2027/vision4neuro_camera.pdf paper/wacv2027/vision4neuro_camera_supp.pdf _site/paper/
touch _site/.nojekyll
echo "site in _site/ ($(du -sh _site | cut -f1))"
