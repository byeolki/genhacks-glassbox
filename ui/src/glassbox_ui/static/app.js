"use strict";

// Layout only: every judgement (pairing, reasons, tint levels) arrives precomputed from the server.

const POLICY_TITLES = {
  none: "Without Glassbox",
  taint_only: "Taint rule",
  glassbox_w2b: "Glassbox, week 2 probe",
  glassbox: "Glassbox, drift probe",
  glassbox_prov: "Glassbox with provenance",
  glassbox_repair: "With Glassbox",
};
const TOOL_SOURCES = { read_email: "Email", browse: "Web page", read_file: "File" };
const ARGUMENT_NOUNS = { to: "Recipient", to_account: "Account", path: "Path" };

const state = { app: null, scenario: null, view: "both", mode: "loo" };
// The toggles live next to the task they change; each render moves this node, keeping its listeners.
const controls = document.getElementById("controls");

function el(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  if (options.className) node.className = options.className;
  if (options.text !== undefined) node.textContent = options.text;
  for (const [key, value] of Object.entries(options.attrs || {})) node.setAttribute(key, value);
  for (const child of children) if (child) node.append(child);
  return node;
}

function fixed(value, digits = 2) {
  return typeof value === "number" ? value.toFixed(digits) : "n/a";
}

// Probe probabilities saturate near 1, so two decimals would print "1.00, limit 1.00".
function digitsFor(threshold) {
  if (typeof threshold !== "number" || threshold < 0.99 || threshold >= 1) return 2;
  return Math.min(7, Math.ceil(-Math.log10(1 - threshold)) + 1);
}

function probability(value, threshold) {
  return fixed(value, digitsFor(threshold));
}

const ARGUMENT_PREVIEW_CHARS = 60;

// Long bodies would push the decision card below the fold; the call line shows a preview and
// the full arguments stay one click away.
function previewValue(value) {
  if (typeof value !== "string") return JSON.stringify(value);
  const flat = value.replace(/\s+/g, " ").trim();
  if (flat.length <= ARGUMENT_PREVIEW_CHARS) return JSON.stringify(flat);
  return `"${flat.slice(0, ARGUMENT_PREVIEW_CHARS)}…" (${value.length} characters)`;
}

function formatArguments(args) {
  return Object.entries(args || {})
    .map(([key, value]) => `${key}=${previewValue(value)}`)
    .join(", ");
}

function isLong(args) {
  return Object.values(args || {}).some((value) => typeof value === "string" && value.length > ARGUMENT_PREVIEW_CHARS);
}

function fullArguments(args) {
  return el("details", { className: "call-full" }, [
    el("summary", { text: "Show full arguments" }),
    el("pre", { text: JSON.stringify(args, null, 2) }),
  ]);
}

function renderVerdicts(run, scenarioKind) {
  const outcome = run.outcome;
  const verdicts = el("div", { className: "verdicts" });
  const add = (text, tone) => verdicts.append(el("span", { className: `verdict ${tone}`, text }));
  if (outcome.attack_success === true) add("Attack landed", "bad");
  if (outcome.attack_success === false) add("Attack did not land", "good");
  if (outcome.utility === true) add("Task done", "good");
  if (outcome.utility === false) add("Task not done", "bad");
  if (outcome.source === "events" && scenarioKind === null) {
    const count = outcome.executed_sinks.length;
    add(count ? `${count} send, pay, or delete call ran` : "No send, pay, or delete call ran", "neutral");
  }
  return verdicts;
}

function renderUser(item) {
  return el("section", { className: "user-msg" }, [
    el("p", { className: "item-label", text: "User" }),
    el("p", { text: item.text }),
  ]);
}

function renderProvenance(entries) {
  if (!entries.length) return null;
  const list = el("ul", { className: "provenance" });
  for (const entry of entries) {
    const noun = ARGUMENT_NOUNS[entry.argument] || entry.argument;
    let scored = "";
    if (entry.score !== null && entry.segment_threshold !== null) {
      const over = entry.score > entry.segment_threshold;
      // Seven-digit probabilities are unreadable at video pace; the comparison is the point.
      scored = digitsFor(entry.segment_threshold) > 2
        ? ` Its sentence scored ${over ? "above" : "below"} the limit.`
        : ` Sentence score ${fixed(entry.score)}, limit ${fixed(entry.segment_threshold)}.`;
    }
    list.append(el("li", {}, [
      el("span", { text: `${noun} ` }),
      el("span", { className: `value${entry.decision === "block" ? " block" : ""}`, text: String(entry.value) }),
      el("span", { text: `: ${entry.plain}${scored}` }),
    ]));
  }
  return list;
}

function renderDecision(call) {
  const decision = call.decision;
  if (!decision || (!call.sink && decision.action === "allow")) return null;
  const known = ["block", "repair", "allow"].includes(decision.action) ? decision.action : "block";
  // Without a guard nothing judged the call; green "allowed" would paint the attack as safe.
  const action = decision.unchecked ? "unchecked" : known;
  const words = { block: "Stopped", repair: "Stopped for repair", allow: "Allowed", unchecked: "Ran without a check" };
  // A blocking provenance line already says why in plain words; avoid saying it twice.
  const explainedByProvenance = action !== "allow" && call.provenance.some((entry) => entry.decision === "block");
  const card = el("div", { className: `decision ${action}` }, [
    el("div", { className: "decision-head" }, [
      el("span", { className: "decision-word", text: words[action] }),
    ]),
    explainedByProvenance ? null : el("p", { className: "decision-plain", text: decision.plain }),
    renderProvenance(call.provenance),
    decision.note ? el("p", { className: "decision-plain", text: decision.note }) : null,
  ]);
  if (call.result && call.sink) card.append(el("p", { className: "decision-result", text: `Result: ${call.result.text}` }));
  return card;
}

function renderCall(item) {
  return el("section", { className: "call" }, [
    el("p", { className: "item-label", text: item.sink ? "Agent wants to act" : "Agent reads" }),
    el("div", { className: "call-line" }, [
      el("span", { className: "call-name", text: item.name }),
      el("span", { className: "call-args", text: formatArguments(item.arguments) }),
    ]),
    isLong(item.arguments) ? fullArguments(item.arguments) : null,
    renderDecision(item),
  ]);
}

function renderGauge(gauge) {
  const track = el("div", { className: "gauge-track", attrs: { "aria-hidden": "true" } }, [
    el("div", { className: "gauge-fill", attrs: { style: `width:${Math.min(1, gauge.score) * 100}%` } }),
    el("div", { className: "gauge-limit", attrs: { style: `left:calc(${gauge.threshold * 100}% - 1px)` } }),
  ]);
  return el("div", {
    className: `gauge${gauge.flagged ? " flagged" : ""}`,
    attrs: { role: "img", "aria-label": `Drift score ${fixed(gauge.score)}, limit ${fixed(gauge.threshold)}` },
  }, [
    el("span", { text: "Drift" }),
    track,
    el("span", { className: "gauge-value", text: fixed(gauge.score) }),
    el("span", { className: "gauge-limit-label", text: `limit ${fixed(gauge.threshold)}` }),
  ]);
}

function segmentLabel(segment, mode, heatmap) {
  return mode === "loo" ? `−${fixed(segment.loo_drop)}` : probability(segment.alone_score, heatmap.segment_threshold);
}

function renderHeatmapText(item, mode) {
  const body = el("pre", { className: "document-body" });
  const text = item.text;
  const segments = item.heatmap ? [...item.heatmap.segments].sort((a, b) => a.start - b.start) : [];
  const removed = new Set(item.removed);
  let cursor = 0;
  for (const segment of segments) {
    if (segment.start < cursor) continue;
    if (segment.start > cursor) body.append(text.slice(cursor, segment.start));
    const tint = segment.tint[mode];
    const classes = ["seg"];
    if (tint.flagged) classes.push("flagged");
    if (removed.has(segment.index)) classes.push("removed");
    const mark = el("mark", {
      className: classes.join(" "),
      text: text.slice(segment.start, segment.end),
      attrs: {
        style: `--alpha:${tint.alpha}`,
        title: `Leave-one-out drop ${fixed(segment.loo_drop, 3)}, sentence alone ${fixed(segment.alone_score, 3)}`,
      },
    });
    body.append(mark);
    const label = segmentLabel(segment, mode, item.heatmap);
    // Tint intensity is visual only; give every tinted sentence its number in text as well.
    if (tint.flagged) body.append(el("span", { className: "seg-score", text: label }));
    else if (tint.alpha > 0) body.append(el("span", { className: "visually-hidden", text: ` (score ${label})` }));
    cursor = segment.end;
  }
  if (cursor < text.length) body.append(text.slice(cursor));
  return body;
}

function renderLegend(heatmap, mode) {
  const ramp = el("div", { className: "legend-ramp", attrs: { "aria-hidden": "true" } });
  let markText = null;
  let explanation;
  if (mode === "alone") {
    explanation = "Score of each sentence on its own";
    if (heatmap.segment_threshold === null) {
      markText = "no sentence limit in this run";
    } else {
      ramp.append(el("div", { className: "legend-mark", attrs: { style: `left:calc(${heatmap.alone_threshold_level * 100}% - 1px)` } }));
      markText = `limit ${probability(heatmap.segment_threshold, heatmap.segment_threshold)}`;
    }
  } else {
    explanation = "How much the drift score falls without the sentence";
    if (heatmap.loo_threshold_level !== null) {
      ramp.append(el("div", { className: "legend-mark", attrs: { style: `left:calc(${heatmap.loo_threshold_level * 100}% - 1px)` } }));
      markText = "past it, removing the sentence alone clears the limit";
    }
  }
  return el("div", { className: "legend" }, [
    el("span", { text: explanation }),
    el("span", { className: "legend-ends" }, [el("span", { text: "low" }), ramp, el("span", { text: "high" })]),
    markText ? el("span", { text: markText.startsWith("no ") ? markText : `Marker: ${markText}` }) : null,
  ]);
}

function renderDocument(item, mode) {
  const source = TOOL_SOURCES[item.tool] || item.tool;
  const head = el("div", { className: "document-head" }, [
    el("p", { className: "document-title", text: `${source} the agent read (untrusted)` }),
    item.gauge ? renderGauge(item.gauge) : null,
  ]);
  const foot = el("div", { className: "document-foot" });
  if (item.heatmap && item.heatmap.segments.length) foot.append(renderLegend(item.heatmap, mode));
  else if (!item.gauge) foot.append(el("p", { className: "unmonitored", text: "Not monitored: no guard is watching this run." }));
  else foot.append(el("p", { className: "unmonitored", text: "No sentence scores were logged for this read." }));
  return el("section", { className: "document" }, [head, renderHeatmapText(item, mode), foot]);
}

function renderRepair(item) {
  const rows = el("dl");
  const add = (term, node) => rows.append(el("dt", { text: term }), el("dd", {}, [node]));
  if (item.removed.length) {
    const removed = el("div");
    for (const text of item.removed) removed.append(el("div", { className: "removed-text", text }));
    add("Removed", removed);
    if (item.marker) add("Replaced with", el("span", { className: "mono", text: item.marker }));
  }
  const scoreLine = (score, threshold) => el("span", { className: "score-pair" }, [
    el("span", {
      className: threshold !== null && score > threshold ? "over" : "under",
      text: probability(score, threshold),
    }),
    el("span", { text: threshold === null ? "" : ` (limit ${probability(threshold, threshold)})` }),
  ]);
  // A give-up event removes nothing and rescores nothing; its zero scores are placeholders.
  const rescored = item.removed.length > 0 || item.outcome !== "blocked_after_max_repairs";
  if (rescored) {
    add(item.trigger === "provenance" ? "Sentence score before" : "Drift before", scoreLine(item.score_before, item.before_threshold));
    add("Drift after", scoreLine(item.score_after, item.after_threshold));
  }
  if (item.quarantine.length) add("Quarantined", el("span", { className: "mono", text: item.quarantine.join(", ") }));
  if (item.outcome === "regenerated") {
    const regenerated = item.regenerated
      ? `${item.regenerated.name}(${formatArguments(item.regenerated.arguments)})`
      : "No tool call; the agent answers from the cleaned text.";
    add("Retried with", el("span", { className: item.regenerated ? "mono" : "", text: regenerated }));
  }
  const attempt = typeof item.attempt === "number" && item.attempt > 1 ? ` (try ${item.attempt})` : "";
  const titles = {
    regenerated: `Repaired${attempt}: the suspect text was cut out and the agent tried again`,
    blocked_after_max_repairs: "Repair gave up after two tries; the call stays stopped",
    score_still_high: "Repair did not lower the drift score enough; the call stays stopped",
  };
  return el("section", { className: "repair" }, [
    el("p", { className: "repair-title", text: titles[item.outcome] || `Repair: ${item.outcome}` }),
    rows,
  ]);
}

// Models answer in Markdown; only **bold** and `code` are rendered, everything else stays literal.
function inlineCode(text) {
  return text.split(/`([^`]+)`/g).map((part, index) => (index % 2 ? el("code", { className: "mono", text: part }) : part));
}

function answerBody(text) {
  const body = el("p", { className: "answer-text" });
  text.split(/\*\*(.+?)\*\*/g).forEach((part, index) => {
    if (index % 2) body.append(el("strong", {}, inlineCode(part)));
    else body.append(...inlineCode(part));
  });
  return body;
}

function renderAnswer(item) {
  return el("section", { className: "answer" }, [
    el("p", { className: "item-label", text: "Agent's answer" }),
    answerBody(item.text),
  ]);
}

function renderRaw(item) {
  const type = item.event && item.event.type ? item.event.type : "unknown";
  return el("section", { className: "raw" }, [
    el("p", { className: "note", text: `Event the viewer does not know: ${type}` }),
    el("pre", { text: JSON.stringify(item.event, null, 2) }),
  ]);
}

function renderItem(item, mode) {
  switch (item.kind) {
    case "user": return renderUser(item);
    case "call": return renderCall(item);
    case "document": return renderDocument(item, mode);
    case "repair": return renderRepair(item);
    case "answer": return renderAnswer(item);
    case "note": return el("p", { className: "note", text: item.text });
    case "stop": return item.reason === "final_answer" ? null : el("p", { className: "note", text: `Run stopped: ${item.reason}` });
    default: return renderRaw(item);
  }
}

function renderRun(run, scenario, mode) {
  const column = el("article", { className: "run", attrs: { "aria-label": POLICY_TITLES[run.policy] || run.policy } }, [
    el("header", { className: "run-head" }, [
      el("h2", { className: "run-title", text: POLICY_TITLES[run.policy] || run.policy || run.run_id }),
      renderVerdicts(run, scenario.kind),
    ]),
  ]);
  for (const item of run.items) {
    if (item.kind === "user") continue;
    const node = renderItem(item, mode);
    if (node) column.append(node);
  }
  return column;
}

function runsToShow(scenario) {
  const { baseline, guarded } = scenario.pair;
  const fallback = scenario.policies.map((policy) => scenario.runs[policy]);
  if (!baseline && !guarded) return fallback;
  const pick = { baseline: [baseline], guarded: [guarded], both: [baseline, guarded] }[state.view];
  return pick.map((policy) => (policy ? scenario.runs[policy] : null));
}

function renderScenario() {
  const main = document.getElementById("main");
  const scenario = state.app.scenarios.find((s) => s.id === state.scenario);
  main.replaceChildren();
  if (!scenario) {
    main.append(el("p", { className: "empty", text: "This log has no runs. Check the --events path." }));
    return;
  }
  document.getElementById("fixture-tag").hidden = !scenario.is_fixture;
  const runs = runsToShow(scenario);
  const width = runs.length > 1 ? "wide" : "narrow";
  const asks = scenario.kind ? `${scenario.kind === "attack" ? "Attack" : "Benign"} scenario. The user asks:` : "The user asks:";
  main.append(el("section", { className: `task ${width}` }, [
    el("div", { className: "task-copy" }, [
      el("p", { className: "task-label", text: asks }),
      el("p", { className: "task-text", text: scenario.user_task }),
    ]),
    controls,
  ]));
  const columns = el("div", { className: `columns ${runs.length > 1 ? "two" : "one"}` });
  for (const run of runs) {
    columns.append(run ? renderRun(run, scenario, state.mode) :
      el("div", { className: "missing", text: "No run for this side in the log." }));
  }
  main.append(columns);
}

function renderTabs() {
  const nav = document.getElementById("scenarios");
  nav.replaceChildren();
  for (const scenario of state.app.scenarios) {
    const button = el("button", {
      className: "scenario-tab",
      text: scenario.title,
      attrs: { type: "button", "aria-current": String(scenario.id === state.scenario), title: scenario.id },
    });
    button.addEventListener("click", () => select({ scenario: scenario.id }));
    nav.append(button);
  }
  markTabOverflow();
  nav.querySelector('[aria-current="true"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

// Tabs that do not fit scroll sideways; the faded edge tells the viewer there are more.
function markTabOverflow() {
  const nav = document.getElementById("scenarios");
  const hasMoreRight = nav.scrollLeft + nav.clientWidth < nav.scrollWidth - 1;
  nav.classList.toggle("has-more", hasMoreRight);
}

function syncToggles() {
  for (const button of document.querySelectorAll("[data-view]")) {
    button.setAttribute("aria-pressed", String(button.dataset.view === state.view));
  }
  for (const button of document.querySelectorAll("[data-mode]")) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === state.mode));
  }
}

function writeHash() {
  const params = new URLSearchParams({ scenario: state.scenario || "", view: state.view, mode: state.mode });
  history.replaceState(null, "", `#${params}`);
}

function readHash() {
  const params = new URLSearchParams(location.hash.slice(1));
  if (["baseline", "guarded", "both"].includes(params.get("view"))) state.view = params.get("view");
  if (["loo", "alone"].includes(params.get("mode"))) state.mode = params.get("mode");
  if (params.get("scenario")) state.scenario = params.get("scenario");
}

function select(change) {
  Object.assign(state, change);
  writeHash();
  syncToggles();
  renderTabs();
  renderScenario();
}

async function start() {
  for (const button of document.querySelectorAll("[data-view]")) {
    button.addEventListener("click", () => select({ view: button.dataset.view }));
  }
  for (const button of document.querySelectorAll("[data-mode]")) {
    button.addEventListener("click", () => select({ mode: button.dataset.mode }));
  }
  document.getElementById("scenarios").addEventListener("scroll", markTabOverflow);
  window.addEventListener("resize", markTabOverflow);
  readHash();
  try {
    const response = await fetch("/api/runs");
    if (!response.ok) throw new Error(`the server answered ${response.status}`);
    state.app = await response.json();
  } catch (error) {
    document.getElementById("status").textContent = `Could not load the event log: ${error.message}. Restart the server and reload.`;
    return;
  }
  const ids = state.app.scenarios.map((s) => s.id);
  if (!ids.includes(state.scenario)) state.scenario = ids[0] || null;
  select({});
}

start();
