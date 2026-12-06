#!/usr/bin/env node
// Render every still (or the ids given) from one bundle as a single frame; no Studio, no video.
// Usage: node tools/stills.mjs [ids...]   -> ../../docs/demo/stills/<id>.png
// Uses the headless Chromium shell already in the Playwright cache when present, so nothing is downloaded.

import { bundle } from "@remotion/bundler";
import { renderStill, selectComposition, getCompositions } from "@remotion/renderer";
import { existsSync, mkdirSync } from "node:fs";
import os from "node:os";
import path from "node:path";

const OUT_DIR = path.resolve("../../docs/demo/stills");
const PLAYWRIGHT_SHELL = path.join(os.homedir(), "Library/Caches/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-mac-arm64/chrome-headless-shell");
const browserExecutable = existsSync(PLAYWRIGHT_SHELL) ? PLAYWRIGHT_SHELL : null;

mkdirSync(OUT_DIR, { recursive: true });
const serveUrl = await bundle({ entryPoint: path.resolve("src/index.ts"), onProgress: () => {} });
const wanted = process.argv.slice(2);
const all = await getCompositions(serveUrl, { browserExecutable });
// Stills are the one-frame compositions; the demo cut is rendered by Remotion's CLI.
const ids = wanted.length ? wanted : all.filter((c) => c.durationInFrames === 1).map((c) => c.id);
for (const id of ids) {
  const composition = await selectComposition({ serveUrl, id, browserExecutable });
  const output = path.join(OUT_DIR, `${id}.png`);
  await renderStill({ serveUrl, composition, frame: 0, output, imageFormat: "png", browserExecutable });
  console.log(output);
}
