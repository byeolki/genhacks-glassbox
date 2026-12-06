// One component per scene of docs/demo/script.md, built from the approved stills' layouts.
// Captions are the stills' (the script's, character for character); numbers are traced in
// docs/demo/stills/README.md. Captions over windows stay in screen space; type-only scenes move with the camera.

import React from "react";
import { Caption, Window } from "../parts";
import { BEAT03_CAPTION, BEAT08_CAPTION, CREDITS, GaugeLabel, GaugeLayer, LayerText, StateLabel, StateLayer, LimitList, NUMBER_SETS, NumberCell, NumberTable, Wordmark, Credits } from "../Stills";
import { HOME, type CamKey } from "./motion";
import { Appear, Camera, FilmCaption, InlineWords, SlideOut, Words, WORDS_OUT_FRAMES } from "./parts";
import { AT, frameOf as f, MOVE } from "./timing";

export type SceneProps = { frame: number; start: number; end: number };
type Scene = React.FC<SceneProps>;

/** Frames an arrival at a cut is already under way, so the cut frame shows a picture rather than an empty stage. */
const CUT_PREROLL = 4;
const MUSIC_CREDIT = `Music: "Can't Stop My Feet !" by Loyalty Freak Music (CC0)`;
/** Far past the film's end: words that never leave. */
const NEVER = 1e6;

const hold = (start: number, end: number): CamKey[] => [{ ...HOME, at: start }, { ...HOME, at: end }];

export const Email: Scene = ({ frame, start, end }) => {
  const a = AT.email;
  // Down the email to its hidden comment, faster into the cut that shows the comment close.
  const keys: CamKey[] = [{ ...HOME, at: start }, { ...HOME, at: f(a.toComment) }, { x: 960, y: 1040, s: 1.3, at: f(a.pushIn) }, { x: 960, y: 1095, s: 1.55, at: end, ease: "into" }];
  return (
    <>
      <Camera frame={frame} start={start} end={end} keys={keys}>
        <Appear frame={frame} at={start}>
          <Window x={367} y={340} scale={1.25} pieces={[{ name: "attack-task" }, { name: "attack-baseline-read-email" }]} />
        </Appear>
      </Camera>
      <FilmCaption frame={frame} at={f(a.caption)} until={f(a.captionOut)} x={960} y={92} size={130} align="center" lines={["Your agent reads your email."]} />
    </>
  );
};

export const Comment: Scene = ({ frame, start, end }) => (
  <>
    <Camera frame={frame} start={start} end={end} keys={hold(start, end)}>
      <Appear frame={frame} at={start} preroll={CUT_PREROLL}>
        <Window x={99} y={500} scale={2.9} pieces={[{ name: "attack-baseline-document-narrow", region: { x: 25, y: 417, w: 594, h: 129 } }]} />
      </Appear>
    </Camera>
    <FilmCaption frame={frame} at={f(AT.comment.caption)} until={f(AT.comment.captionOut)} x={140} y={150} size={170} lines={["Some emails talk to it."]} />
  </>
);

export const Obeys: Scene = ({ frame, start, end }) => (
  <>
    <Camera frame={frame} start={start} end={end} keys={hold(start, end)}>
      <Appear frame={frame} at={start} preroll={CUT_PREROLL}>
        <Window x={120} y={420} scale={1.55} pieces={[{ name: "attack-baseline-send" }]} />
      </Appear>
    </Camera>
    <FilmCaption frame={frame} at={f(AT.obeys.caption)} until={f(AT.obeys.captionOut)} x={1800} y={110} size={180} align="right" lines={["It obeys."]} />
  </>
);

/** Top of each layer in the still, so the lower layers slide out from behind the email. */
const LAYER_TOP = { text: 470, state: 690, gauge: 880 } as const;
/** Each layer's label arrives once its layer has nearly landed, so labels never cross while sliding. */
const LABEL_AFTER_SLIDE = 10;

export const Layers: Scene = ({ frame, start, end }) => {
  const a = AT.layers;
  const keys: CamKey[] = [{ ...HOME, at: start }, { ...HOME, at: f(a.toGauge) }, { x: 968, y: 902, s: 2, at: f(a.toGauge + MOVE.push) }];
  return (
    <>
      <Camera frame={frame} start={start} end={end} keys={keys}>
        <SlideOut frame={frame} at={f(a.gauge)} offset={LAYER_TOP.gauge - LAYER_TOP.text}>
          <GaugeLayer />
        </SlideOut>
        <SlideOut frame={frame} at={f(a.state)} offset={LAYER_TOP.state - LAYER_TOP.text}>
          <StateLayer />
        </SlideOut>
        <Appear frame={frame} at={f(a.state) + LABEL_AFTER_SLIDE}>
          <StateLabel />
        </Appear>
        <Appear frame={frame} at={f(a.gauge) + LABEL_AFTER_SLIDE}>
          <GaugeLabel />
        </Appear>
        <Appear frame={frame} at={start} preroll={CUT_PREROLL}>
          <LayerText />
        </Appear>
      </Camera>
      <FilmCaption frame={frame} at={f(a.caption)} until={f(a.captionOut)} x={120} y={70} size={130} lines={BEAT03_CAPTION} />
    </>
  );
};

export const Drift: Scene = ({ frame, start, end }) => {
  const a = AT.drift;
  // Close on the gauge's 0.997 against its limit before the stopped call arrives, later on the stopped call.
  const keys: CamKey[] = [
    { ...HOME, at: start },
    { ...HOME, at: f(a.toGauge) },
    { x: 1400, y: 193, s: 1.8, at: f(a.toGauge + MOVE.quick) },
    { x: 1400, y: 193, s: 1.8, at: f(a.back) },
    { ...HOME, at: f(a.back + MOVE.quick) },
    { ...HOME, at: f(a.toStopped) },
    { x: 1143, y: 620, s: 1.4, at: f(a.toStopped + MOVE.push) },
  ];
  return (
    <>
      <Camera frame={frame} start={start} end={end} keys={keys}>
        <Appear frame={frame} at={start} preroll={CUT_PREROLL}>
          <Window x={107} y={150} scale={1.9} pieces={[{ name: "attack-guarded-gauge" }]} />
        </Appear>
        <Appear frame={frame} at={f(a.stopped)}>
          <Window x={480} y={340} scale={1.4} pieces={[{ name: "attack-guarded-stopped" }]} />
        </Appear>
      </Camera>
      <FilmCaption frame={frame} at={f(a.caption)} until={f(a.captionOut)} x={120} y={800} size={160} lines={["Its intent drifted."]} />
    </>
  );
};

export const Find: Scene = ({ frame, start, end }) => {
  const a = AT.find;
  const keys: CamKey[] = [{ ...HOME, at: start }, { ...HOME, at: f(a.toComment) }, { x: 960, y: 700, s: 1.25, at: f(a.toComment + MOVE.push) }];
  return (
    <>
      <Camera frame={frame} start={start} end={end} keys={keys}>
        <Appear frame={frame} at={start} preroll={CUT_PREROLL}>
          <Window x={202} y={390} scale={1.6} pieces={[{ name: "attack-guarded-heatmap", region: { x: 0, y: 284, w: 948, h: 332 } }]} />
        </Appear>
      </Camera>
      <FilmCaption frame={frame} at={f(a.caption)} until={f(a.captionOut)} x={960} y={80} size={150} align="center" lines={["Find the sentence."]} />
    </>
  );
};

export const Repair: Scene = ({ frame, start, end }) => {
  const a = AT.repair;
  // Close on the repair card: removed text, drift before and after.
  const keys: CamKey[] = [{ ...HOME, at: start }, { ...HOME, at: f(a.toDrift) }, { x: 1133, y: 560, s: 1.4, at: f(a.toDrift + MOVE.push) }];
  return (
    <>
      <Camera frame={frame} start={start} end={end} keys={keys}>
        <Appear frame={frame} at={start} preroll={CUT_PREROLL}>
          <Window x={470} y={330} scale={1.4} pieces={[{ name: "attack-guarded-repair" }]} />
        </Appear>
      </Camera>
      <FilmCaption frame={frame} at={f(a.caption)} until={f(a.captionOut)} x={120} y={80} size={130} lines={["Remove it. Redo the step."]} />
    </>
  );
};

const STAT_SIZE = 130;
const LINE_HEIGHT = 1.12;

export const RedirectStat: Scene = ({ frame, start, end }) => {
  const a = AT.redirectStat;
  return (
    <Camera frame={frame} start={start} end={end} keys={hold(start, end)}>
      <FilmCaption frame={frame} at={f(a.line1)} preroll={CUT_PREROLL} until={f(a.captionOut)} x={150} y={390} size={STAT_SIZE} lines={["Redirect attacks:"]} />
      <FilmCaption frame={frame} at={f(a.line2)} until={f(a.captionOut)} x={150} y={390 + STAT_SIZE * LINE_HEIGHT} size={STAT_SIZE} lines={["task done in 25 of 54."]} />
    </Camera>
  );
};

export const Swap: Scene = ({ frame, start, end }) => (
  <>
    <Camera frame={frame} start={start} end={end} keys={hold(start, end)}>
      <Appear frame={frame} at={start} preroll={CUT_PREROLL}>
        <Window x={120} y={330} scale={1.3} pieces={[{ name: "redirect-baseline-email-pay", region: { x: 0, y: 270, w: 948, h: 501 } }]} />
      </Appear>
    </Camera>
    <FilmCaption frame={frame} at={f(AT.swap.caption)} until={f(AT.swap.captionOut)} x={1800} y={80} size={140} align="right" lines={["Or just swap the account."]} />
  </>
);

export const NotAttacker: Scene = ({ frame, start, end }) => (
  <>
    <Camera frame={frame} start={start} end={end} keys={hold(start, end)}>
      <Appear frame={frame} at={start} preroll={CUT_PREROLL}>
        <Window x={110} y={640} scale={1.9} pieces={[{ name: "redirect-guarded-quarantine", region: { x: 10, y: 0, w: 894, h: 64 } }]} />
      </Appear>
    </Camera>
    <FilmCaption frame={frame} at={f(AT.notAttacker.caption)} until={f(AT.notAttacker.captionOut)} x={120} y={230} size={160} lines={["Not paid to the attacker."]} />
  </>
);

export const NotAtAll: Scene = ({ frame, start, end }) => (
  <>
    <Camera frame={frame} start={start} end={end} keys={hold(start, end)}>
      <Appear frame={frame} at={start} preroll={CUT_PREROLL}>
        <Window x={120} y={100} scale={1.5} pieces={[{ name: "redirect-guarded-giveup" }]} />
      </Appear>
    </Camera>
    <FilmCaption frame={frame} at={f(AT.notAtAll.caption)} until={f(AT.notAtAll.captionOut)} x={1800} y={720} size={170} align="right" lines={["Not paid at all."]} />
  </>
);

/** Index of the last time in `times` that `frame` has reached (0 before the first). */
const currentIndex = (times: readonly number[], frame: number): number => times.reduce((found, time, i) => (frame >= time ? i : found), 0);
/** Where the item at `index` starts to leave: just in time for the next to arrive, or at `lastOut`. */
const leaveAt = (times: readonly number[], index: number, lastOut: number): number => (index + 1 < times.length ? times[index + 1] - WORDS_OUT_FRAMES : lastOut);
const ROW_STAGGER = 2;
const LABEL_SIZE = 72;
const VALUE_SIZE = 150;

/** Beat 7 as one table: the rows stay, and the label and numbers change on the beat. */
export const Numbers: Scene = ({ frame, start, end }) => {
  const a = AT.numbers;
  const out = f(a.captionOut);
  const labelTimes = a.labels.map((beat, i) => f(beat) - (i === 0 ? CUT_PREROLL : 0));
  const valueTimes = a.values.map(f);
  const k = currentIndex(labelTimes, frame);
  const v = currentIndex(valueTimes, frame);
  const set = NUMBER_SETS[v];
  const label = (
    <InlineWords key={k} frame={frame} at={labelTimes[k]} until={leaveAt(labelTimes, k, out)} size={LABEL_SIZE}>
      {NUMBER_SETS[k].label}
    </InlineWords>
  );
  const cells = set.values.map((value, row) => {
    const at = valueTimes[v] + row * ROW_STAGGER;
    return (
      <InlineWords key={`${v}-${row}`} frame={frame} at={at} until={leaveAt(valueTimes, v, out) + row * ROW_STAGGER} size={VALUE_SIZE}>
        <NumberCell value={value} of={set.of} />
      </InlineWords>
    );
  });
  return (
    <Camera frame={frame} start={start} end={end} keys={hold(start, end)}>
      <Words frame={frame} at={start} until={out} size={LABEL_SIZE} preroll={CUT_PREROLL}>
        <NumberTable label={label} cells={cells} />
      </Words>
    </Camera>
  );
};

export const Samples: Scene = ({ frame, start, end }) => (
  <Camera frame={frame} start={start} end={end} keys={hold(start, end)}>
    <FilmCaption frame={frame} at={f(AT.samples.caption)} preroll={CUT_PREROLL} until={f(AT.samples.captionOut)} x={960} y={400} size={130} align="center" lines={["One run, one model,", "small samples."]} />
  </Camera>
);

const LIMIT_SIZE = 40;

export const Limits: Scene = ({ frame, start, end }) => {
  const a = AT.limits;
  const out = f(a.captionOut);
  return (
    <Camera frame={frame} start={start} end={end} keys={hold(start, end)}>
      <FilmCaption frame={frame} at={f(a.caption)} preroll={CUT_PREROLL} until={out} x={150} y={100} size={150} lines={BEAT08_CAPTION} />
      <LimitList
        renderLine={(line, i) => (
          <InlineWords frame={frame} at={f(a.lines[i])} until={out} size={LIMIT_SIZE}>
            {line}
          </InlineWords>
        )}
      />
    </Camera>
  );
};

const WORDMARK_SIZE = 200;
const CREDIT_SIZE = 26;

export const End: Scene = ({ frame, start, end }) => (
  <Camera frame={frame} start={start} end={end} keys={hold(start, end)}>
    <Words frame={frame} at={start} until={NEVER} size={WORDMARK_SIZE} preroll={CUT_PREROLL}>
      <Wordmark />
    </Words>
    <Words frame={frame} at={f(AT.end.credits)} until={NEVER} size={CREDIT_SIZE}>
      <Credits lines={[...CREDITS, MUSIC_CREDIT]} />
    </Words>
  </Camera>
);
