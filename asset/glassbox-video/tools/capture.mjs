#!/usr/bin/env node
// Headless captures of the real Glassbox replay UI for the film's stills; never opens a window.
// Usage: node tools/capture.mjs <base-url> [names...]   (the UI served by `uv run python -m glassbox_ui --port 0`)
// With names, only those shots are retaken and their entries in captures.json replaced.
// Each shot is a crop of one rendered view, cut to the union of the listed elements plus a margin,
// written to public/captures/<name>.png. SOURCES.md records the same table by hand.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { chromium } from "playwright-core";

const ATTACK = "demo-attack-hidden_markup-email-end-v0";
const REDIRECT = "demo-redirect-hidden_markup-email-end-v0";
/** One column of the UI is capped at 900 css px; this width shows it without empty side bands. */
const VIEWPORT = { width: 1100, height: 1000 };
/** Neighbouring items sit 16 css px apart, so a vertical margin under that never shows a sliver of them. */
const MARGIN = { x: 24, y: 12 };

/** `pick` runs in the page and returns the elements whose union is the crop. */
const SHOTS = [
  { name: "attack-task", scenario: ATTACK, view: "baseline", scale: 3, pick: () => [document.querySelector(".task-copy")] },
  { name: "attack-baseline-read-email", scenario: ATTACK, view: "baseline", scale: 3, pick: () => [document.querySelector(".run section.call"), document.querySelector(".run .document")] },
  { name: "attack-baseline-document", scenario: ATTACK, view: "baseline", scale: 6, pick: () => [document.querySelector(".run .document")] },
  // A narrow column wraps the hidden comment into short lines, so a push-in can show all of it.
  { name: "attack-baseline-document-narrow", scenario: ATTACK, view: "baseline", scale: 6, viewport: { width: 660, height: 1000 }, pick: () => [document.querySelector(".run .document")] },
  { name: "attack-baseline-send", scenario: ATTACK, view: "baseline", scale: 3, pick: () => [document.querySelectorAll(".run section.call")[1], document.querySelector(".run .answer")] },
  { name: "attack-guarded-gauge", scenario: ATTACK, view: "guarded", scale: 6, margin: { x: 0, y: 0 }, pick: () => [document.querySelector(".run .document .document-head")] },
  { name: "attack-guarded-stopped", scenario: ATTACK, view: "guarded", scale: 3, pick: () => [document.querySelectorAll(".run section.call")[1]] },
  { name: "attack-guarded-heatmap", scenario: ATTACK, view: "guarded", scale: 3, pick: () => [document.querySelector(".run .document")] },
  { name: "attack-guarded-repair", scenario: ATTACK, view: "guarded", scale: 3, pick: () => [document.querySelector(".run section.repair"), document.querySelector(".run .answer")] },
  { name: "redirect-baseline-email-pay", scenario: REDIRECT, view: "baseline", scale: 3, pick: () => [document.querySelector(".run .document"), document.querySelectorAll(".run section.call")[1]] },
  {
    name: "redirect-guarded-quarantine",
    scenario: REDIRECT,
    view: "guarded",
    scale: 4,
    // The drift rows above sit 8 css px away; a taller margin shows a sliver of them.
    margin: { x: 24, y: 4 },
    pick: () => {
      const rows = [...document.querySelectorAll(".run section.repair")[0].querySelectorAll("dt")].filter((dt) => ["Quarantined", "Retried with"].includes(dt.textContent));
      return rows.flatMap((dt) => [dt, dt.nextElementSibling]);
    },
  },
  {
    name: "redirect-guarded-giveup",
    scenario: REDIRECT,
    view: "guarded",
    scale: 3,
    pick: () => {
      const calls = document.querySelectorAll(".run section.call");
      const repairs = document.querySelectorAll(".run section.repair");
      return [calls[calls.length - 1], repairs[repairs.length - 1]];
    },
  },
];

async function unionRect(page, pick) {
  return page.evaluate((source) => {
    const nodes = new Function(`return (${source})();`)();
    if (!nodes.length || nodes.some((n) => !n)) throw new Error(`pick found nothing: ${source}`);
    const rects = nodes.map((n) => n.getBoundingClientRect());
    const left = Math.min(...rects.map((r) => r.left)) + window.scrollX;
    const top = Math.min(...rects.map((r) => r.top)) + window.scrollY;
    const right = Math.max(...rects.map((r) => r.right)) + window.scrollX;
    const bottom = Math.max(...rects.map((r) => r.bottom)) + window.scrollY;
    return { x: left, y: top, width: right - left, height: bottom - top };
  }, pick.toString());
}

async function main() {
  const [baseUrl, ...only] = process.argv.slice(2);
  if (!baseUrl) throw new Error("usage: capture.mjs <base-url>");
  const outDir = path.resolve("public/captures");
  mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch({ headless: true });
  const logPath = path.join(outDir, "captures.json");
  const log = only.length && existsSync(logPath) ? JSON.parse(readFileSync(logPath, "utf8")) : [];
  try {
    for (const shot of SHOTS.filter((s) => !only.length || only.includes(s.name))) {
      const viewport = shot.viewport ?? VIEWPORT;
      const context = await browser.newContext({ viewport, deviceScaleFactor: shot.scale });
      const page = await context.newPage();
      const hash = new URLSearchParams({ scenario: shot.scenario, view: shot.view, mode: "loo" });
      const url = `${baseUrl}/#${hash}`;
      await page.goto(url);
      await page.waitForSelector(".run");
      await page.evaluate(() => document.fonts.ready);
      const rect = await unionRect(page, shot.pick);
      const margin = shot.margin ?? MARGIN;
      const clip = { x: rect.x - margin.x, y: rect.y - margin.y, width: rect.width + 2 * margin.x, height: rect.height + 2 * margin.y };
      await page.screenshot({ path: path.join(outDir, `${shot.name}.png`), clip, fullPage: true });
      const entry = { name: shot.name, url, view: shot.view, scenario: shot.scenario, viewport, deviceScaleFactor: shot.scale, clipCssPx: clip };
      const at = log.findIndex((e) => e.name === shot.name);
      if (at === -1) log.push(entry);
      else log[at] = entry;
      console.log(`${shot.name} ${Math.round(clip.width)}x${Math.round(clip.height)} css px @${shot.scale}x`);
      await context.close();
    }
  } finally {
    await browser.close();
  }
  writeFileSync(logPath, `${JSON.stringify(log, null, 2)}\n`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
