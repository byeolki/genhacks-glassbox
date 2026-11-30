// Headless screenshots of every scenario for the U1 visual check; never opens a window.
// Usage: NODE_PATH=<dir containing playwright-core> node ui/tests/screenshots.cjs <base-url> <out-dir> [scenario,ids]
"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright-core");

const VIEWPORTS = [
  { width: 1440, height: 900 },
  { width: 1920, height: 1080 },
];
const SHOTS = [
  { view: "baseline", mode: "loo" },
  { view: "guarded", mode: "loo" },
  { view: "both", mode: "loo" },
  { view: "guarded", mode: "alone" },
];
// Small UI tags may sit under the 16 px body-text floor; everything else must not.
const SMALL_TEXT_ALLOWED = new Set(["fixture-tag", "seg-score", "raw"]);

async function smallestBodyText(page) {
  return page.evaluate((allowed) => {
    let smallest = Infinity;
    let where = "";
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const node = walker.currentNode;
      const parent = node.parentElement;
      if (!node.textContent.trim() || !parent || parent.closest("[hidden]")) continue;
      if ([...allowed].some((name) => parent.closest(`.${name}`))) continue;
      const size = parseFloat(getComputedStyle(parent).fontSize);
      if (size < smallest) {
        smallest = size;
        where = `${parent.className || parent.tagName}: ${node.textContent.trim().slice(0, 40)}`;
      }
    }
    return { smallest, where };
  }, [...SMALL_TEXT_ALLOWED]);
}

async function main() {
  const [baseUrl, outDir, scenarioList] = process.argv.slice(2);
  if (!baseUrl || !outDir) throw new Error("usage: screenshots.cjs <base-url> <out-dir> [scenario,ids]");
  const only = scenarioList ? new Set(scenarioList.split(",")) : null;
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage();
    await page.goto(baseUrl);
    const runs = await (await page.request.get(`${baseUrl}/api/runs`)).json();
    for (const viewport of VIEWPORTS) {
      await page.setViewportSize(viewport);
      for (const scenario of runs.scenarios.filter((s) => !only || only.has(s.id))) {
        for (const shot of SHOTS) {
          const hash = new URLSearchParams({ scenario: scenario.id, ...shot });
          await page.goto(`${baseUrl}/#${hash}`);
          await page.reload();
          await page.waitForSelector(".run");
          const name = `${scenario.id}-${shot.view}-${shot.mode}-${viewport.width}x${viewport.height}`;
          await page.screenshot({ path: path.join(outDir, `${name}.png`) });
          await page.screenshot({ path: path.join(outDir, `${name}-full.png`), fullPage: true });
          const overflow = await page.evaluate(
            () => document.documentElement.scrollWidth > document.documentElement.clientWidth,
          );
          const text = await smallestBodyText(page);
          console.log(`${name} smallest=${text.smallest}px (${text.where}) horizontalOverflow=${overflow}`);
        }
      }
    }
  } finally {
    await browser.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
