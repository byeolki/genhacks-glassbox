#!/bin/sh
# Tile every still into docs/demo/stills/contact-sheet.png, four per row (adapted from the film-style sheet.sh).
set -eu
STILLS=../../docs/demo/stills
TMP=$(mktemp -d)
i=0
for f in "$STILLS"/beat-*.png; do cp "$f" "$TMP/$(printf %03d $i).png"; i=$((i+1)); done
COLS=4
ROWS=$(( (i + COLS - 1) / COLS ))
/opt/homebrew/bin/ffmpeg -v error -y -i "$TMP/%03d.png" -vf "scale=640:-1,tile=${COLS}x${ROWS}:padding=8:color=gray" -frames:v 1 "$STILLS/contact-sheet.png"
rm -r "$TMP"
