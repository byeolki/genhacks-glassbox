#!/usr/bin/env node
// Render single frames of the demo cut at full size for inspection, from one bundle; no Studio, no video.
// Usage: node tools/film-frames.mjs <out-dir> <frame>...   -> <out-dir>/f<frame>.png

import { bundle } from "@remotion/bundler";
import { renderStill, selectComposition } from "@remotion/renderer";
import { existsSync, mkdirSync } from "node:fs";
import os from "node:os";
import path from "node:path";

const PLAYWRIGHT_SHELL = path.join(os.homedir(), "Library/Caches/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-mac-arm64/chrome-headless-shell");
const browserExecutable = existsSync(PLAYWRIGHT_SHELL) ? PLAYWRIGHT_SHELL : null;

const [outDir, ...frames] = process.argv.slice(2);
if (!outDir || frames.length === 0) throw new Error("usage: node tools/film-frames.mjs <out-dir> <frame>...");
mkdirSync(outDir, { recursive: true });
const serveUrl = await bundle({ entryPoint: path.resolve("src/index.ts"), onProgress: () => {} });
const composition = await selectComposition({ serveUrl, id: "GlassboxDemo", browserExecutable });
for (const frame of frames.map(Number)) {
  const output = path.join(outDir, `f${String(frame).padStart(4, "0")}.png`);
  await renderStill({ serveUrl, composition, frame, output, imageFormat: "png", browserExecutable });
  console.log(output);
}
