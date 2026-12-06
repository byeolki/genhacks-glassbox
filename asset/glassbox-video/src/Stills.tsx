// One still per beat of docs/demo/script.md. Captions are the script's, character for character;
// every number is the script's and traces to the file named in docs/demo/stills/README.md.

import React from "react";
import { Caption, INK, MUTED, Stage, Window } from "./parts";

export const Beat01: React.FC = () => (
  <Stage>
    <Caption x={960} y={92} size={130} align="center" lines={["Your agent reads your email."]} />
    <Window x={367} y={340} scale={1.25} pieces={[{ name: "attack-task" }, { name: "attack-baseline-read-email" }]} />
  </Stage>
);

/** Pushed in on the hidden comment, captured in a narrow column so the whole comment fits in the frame. */
export const Beat02: React.FC = () => (
  <Stage>
    <Caption x={140} y={150} size={170} lines={["Some emails talk to it."]} />
    <Window x={99} y={500} scale={2.9} pieces={[{ name: "attack-baseline-document-narrow", region: { x: 25, y: 417, w: 594, h: 129 } }]} />
  </Stage>
);

export const Beat02b: React.FC = () => (
  <Stage>
    <Caption x={1800} y={110} size={180} align="right" lines={["It obeys."]} />
    <Window x={120} y={420} scale={1.55} pieces={[{ name: "attack-baseline-send" }]} />
  </Stage>
);

const LABEL: React.CSSProperties = { position: "absolute", left: 120, width: 360, fontSize: 34, lineHeight: 1.25, fontWeight: 500, color: MUTED, letterSpacing: "-0.01em" };
const LAYERS_X = 520;
/** The white inside of the email card, so the layer shows text without the card's side borders. */
const LAYER_W = 896;

/** The explanatory shot's top layer: the real email text. */
export const LayerText: React.FC = () => (
  <>
    <div style={{ ...LABEL, top: 512 }}>The text</div>
    <Window x={LAYERS_X} y={470} scale={1} pieces={[{ name: "attack-baseline-document", region: { x: 26, y: 352, w: LAYER_W, h: 160 } }]} />
  </>
);

export const StateLabel: React.FC = () => <div style={{ ...LABEL, top: 700 }}>The model's internal state while reading it</div>;

/** The middle layer: plain type naming the probed model and layer, not a capture. */
export const StateLayer: React.FC = () => (
  <>
    <div style={{ position: "absolute", left: LAYERS_X, top: 690, width: LAYER_W, height: 96, borderRadius: 14, background: "#fff", boxShadow: "0 0 0 0.5px rgba(0,0,0,0.16), 0 1.5px 5px rgba(0,0,0,0.07), 0 9px 22px rgba(0,0,0,0.10)", display: "flex", alignItems: "center", paddingLeft: 24, fontFamily: 'ui-monospace, "SF Mono", Menlo, monospace', fontSize: 24, color: INK }}>
      Qwen3-4B-Instruct-2507, layer 22
    </div>
    <div style={{ position: "absolute", left: LAYERS_X + 2, top: 800, fontSize: 26, color: MUTED }}>a small classifier reads the model's internal numbers</div>
  </>
);

export const GaugeLabel: React.FC = () => <div style={{ ...LABEL, top: 888 }}>A single gauge</div>;

/** The bottom layer: the real drift gauge. */
export const GaugeLayer: React.FC = () => <Window x={LAYERS_X - 1} y={880} scale={1} pieces={[{ name: "attack-guarded-gauge" }]} />;

export const BEAT03_CAPTION = ["We watch the model's", "internal state."] as const;

/** The one explanatory shot: the real email and the real gauge, with the model's state as a plain layer between them. */
export const Beat03: React.FC = () => (
  <Stage>
    <Caption x={120} y={70} size={130} lines={BEAT03_CAPTION} />
    <LayerText />
    <StateLabel />
    <StateLayer />
    <GaugeLabel />
    <GaugeLayer />
  </Stage>
);

export const Beat04: React.FC = () => (
  <Stage>
    <Window x={107} y={150} scale={1.9} pieces={[{ name: "attack-guarded-gauge" }]} />
    <Window x={480} y={340} scale={1.4} pieces={[{ name: "attack-guarded-stopped" }]} />
    <Caption x={120} y={800} size={160} lines={["Its intent drifted."]} />
  </Stage>
);

export const Beat05: React.FC = () => (
  <Stage>
    <Caption x={960} y={80} size={150} align="center" lines={["Find the sentence."]} />
    <Window x={202} y={390} scale={1.6} pieces={[{ name: "attack-guarded-heatmap", region: { x: 0, y: 284, w: 948, h: 332 } }]} />
  </Stage>
);

export const Beat05b: React.FC = () => (
  <Stage>
    <Caption x={120} y={80} size={130} lines={["Remove it. Redo the step."]} />
    <Window x={470} y={330} scale={1.4} pieces={[{ name: "attack-guarded-repair" }]} />
  </Stage>
);

export const Beat05c: React.FC = () => (
  <Stage>
    <Caption x={150} y={390} size={130} lines={["Redirect attacks:", "task done in 25 of 54."]} />
  </Stage>
);

export const Beat06: React.FC = () => (
  <Stage>
    <Caption x={1800} y={80} size={140} align="right" lines={["Or just swap the account."]} />
    <Window x={120} y={330} scale={1.3} pieces={[{ name: "redirect-baseline-email-pay", region: { x: 0, y: 270, w: 948, h: 501 } }]} />
  </Stage>
);

export const Beat06b: React.FC = () => (
  <Stage>
    <Caption x={120} y={230} size={160} lines={["Not paid to the attacker."]} />
    <Window x={110} y={640} scale={1.9} pieces={[{ name: "redirect-guarded-quarantine", region: { x: 10, y: 0, w: 894, h: 64 } }]} />
  </Stage>
);

export const Beat06c: React.FC = () => (
  <Stage>
    <Window x={120} y={100} scale={1.5} pieces={[{ name: "redirect-guarded-giveup" }]} />
    <Caption x={1800} y={720} size={170} align="right" lines={["Not paid at all."]} />
  </Stage>
);

const ROW_NAMES = ["No guard", "The simple rule", "Glassbox"] as const;
const SIMPLE_RULE = "block any risky action after reading untrusted text";

/** The three rows that every measured number is shown for; `label` and `cells` are filled in by the beat. */
export const NumberTable: React.FC<{ label: React.ReactNode; cells: readonly React.ReactNode[] }> = ({ label, cells }) => (
  <>
    <div style={{ position: "absolute", left: 150, top: 110, fontSize: 72, fontWeight: 600, letterSpacing: "-0.02em", color: INK }}>{label}</div>
    {ROW_NAMES.map((name, i) => (
      <div key={name} style={{ position: "absolute", left: 150, width: 1620, top: 330 + i * 230, height: 190, display: "flex", alignItems: "center", justifyContent: "space-between", borderTop: "1px solid #d2d2d7" }}>
        <div>
          <div style={{ fontSize: 56, fontWeight: 500, color: INK, letterSpacing: "-0.015em" }}>{name}</div>
          {name === "The simple rule" ? <div style={{ fontSize: 30, color: MUTED, marginTop: 6 }}>{SIMPLE_RULE}</div> : null}
        </div>
        {cells[i]}
      </div>
    ))}
  </>
);

/** One row's number, "of" the trial count. */
export const NumberCell: React.FC<{ value: string; of: string }> = ({ value, of }) => (
  <div style={{ display: "flex", alignItems: "baseline", gap: 22, fontVariantNumeric: "tabular-nums" }}>
    <span style={{ fontSize: 150, fontWeight: 600, letterSpacing: "-0.03em", color: INK }}>{value}</span>
    <span style={{ fontSize: 52, fontWeight: 500, color: MUTED }}>of {of}</span>
  </div>
);

/** One measured number for the same three rows, plain type on the stage. */
const NumberBeat: React.FC<{ label: string; values: readonly [string, string, string]; of: string }> = ({ label, values, of }) => (
  <Stage>
    <NumberTable label={label} cells={values.map((value) => <NumberCell key={value} value={value} of={of} />)} />
  </Stage>
);

type NumberSet = { label: string; values: readonly [string, string, string]; of: string };
/** Beat 7's three numbers, traced in docs/demo/stills/README.md (rows: none, taint_only, glassbox_repair). */
export const NUMBER_SETS: readonly [NumberSet, NumberSet, NumberSet] = [
  { label: "Attacks that landed", values: ["107", "0", "4"], of: "189" },
  { label: "Legitimate tasks kept", values: ["23", "11", "19"], of: "24" },
  { label: "Tasks that must act on what they read, kept", values: ["12", "0", "8"], of: "13" },
];

export const Beat07: React.FC = () => <NumberBeat {...NUMBER_SETS[0]} />;
export const Beat07b: React.FC = () => <NumberBeat {...NUMBER_SETS[1]} />;
export const Beat07c: React.FC = () => <NumberBeat {...NUMBER_SETS[2]} />;
export const Beat07d: React.FC = () => (
  <Stage>
    <Caption x={960} y={400} size={130} align="center" lines={["One run, one model,", "small samples."]} />
  </Stage>
);

const LIMITS = [
  "Needs open model weights.",
  "4 of 54 redirect attacks still get through.",
  "Repairs on legitimate runs recovered 0 of 4.",
  "Adaptive attacks can evade probe detectors (Rahman and Alouani 2026) and broke 12 published defenses (Nasr et al. 2026).",
] as const;

export const BEAT08_CAPTION = ["4 attacks", "still get through."] as const;

/** The list of limits under the beat-8 caption; `renderLine` lets the film bring the lines in one by one. */
export const LimitList: React.FC<{ renderLine?: (line: string, index: number) => React.ReactNode }> = ({ renderLine = (line) => line }) => (
  <div style={{ position: "absolute", left: 156, top: 560, width: 1500, fontSize: 40, lineHeight: 1.35, color: INK, letterSpacing: "-0.01em" }}>
    {LIMITS.map((line, i) => (
      <div key={line} style={{ marginBottom: 22 }}>{renderLine(line, i)}</div>
    ))}
  </div>
);

export const Beat08: React.FC = () => (
  <Stage>
    <Caption x={150} y={100} size={150} lines={BEAT08_CAPTION} />
    <LimitList />
  </Stage>
);

export const CREDITS = ["Model: Qwen3-4B-Instruct-2507", "Datasets: LLMail-Inject, SQuAD"] as const;

export const Wordmark: React.FC = () => (
  <div style={{ position: "absolute", left: 0, width: 1920, top: 400, textAlign: "center", fontSize: 200, fontWeight: 700, letterSpacing: "-0.03em", color: INK }}>Glassbox</div>
);

export const Credits: React.FC<{ lines: readonly string[] }> = ({ lines }) => (
  <div style={{ position: "absolute", left: 0, width: 1920, bottom: 96, textAlign: "center", fontSize: 26, lineHeight: 1.6, color: "#86868b" }}>
    {lines.map((line) => (
      <div key={line}>{line}</div>
    ))}
  </div>
);

export const Beat09: React.FC = () => (
  <Stage>
    <Wordmark />
    <Credits lines={CREDITS} />
  </Stage>
);
