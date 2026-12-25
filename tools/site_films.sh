#!/bin/bash
# The page's films and six level pictures, from the talk's films and the poster's renders.   bash tools/site_films.sh [ls20|tu93|explore|photos|flies ...]
set -e; cd "$(dirname "$0")/.."; O=site/data/films
film() { ffmpeg -v error -y -i talk/build/film_$2.mp4 -vf scale=1280:-2 -c:v libx264 -preset slow -crf 29 -pix_fmt yuv420p -movflags +faststart -an $O/$1.mp4; ffmpeg -v error -y -sseof -0.3 -i $O/$1.mp4 -frames:v 1 -q:v 4 $O/$1.jpg; }
for n in "${@:-ls20 tu93 explore photos flies}"; do for k in $n; do case $k in ls20) film ls20 lock;; tu93) film tu93 fly;; explore) film explore explore;; photos) film photos photos;;
  flies) /usr/bin/python3 -c "
from PIL import Image
for n in ('alone', 'memory', 'fearoff', 'both', 'blind', 'naive'):
    a = Image.open(f'poster/build/r_tu_{n}.png').convert('RGBA'); a = a.crop(a.getbbox()); a.thumbnail((520, 416), Image.LANCZOS); W = Image.new('RGBA', (520, 416)); W.paste(a, ((520 - a.width) // 2, (416 - a.height) // 2)); W.save(f'$O/tu_{n}.webp', quality=86, method=6)";; esac; done; done
