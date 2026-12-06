// The whole demo cut: scenes in order, each from its cut to the next, on the timing table's frames.

import React from "react";
import { useCurrentFrame } from "remotion";
import { Stage } from "../parts";
import * as Scenes from "./scenes";
import { Effects, Music } from "./sound";
import { CUT, frameOf, type SceneId } from "./timing";

const SCENE_OF: Record<SceneId, React.FC<Scenes.SceneProps>> = {
  email: Scenes.Email,
  comment: Scenes.Comment,
  obeys: Scenes.Obeys,
  layers: Scenes.Layers,
  drift: Scenes.Drift,
  find: Scenes.Find,
  repair: Scenes.Repair,
  redirectStat: Scenes.RedirectStat,
  swap: Scenes.Swap,
  notAttacker: Scenes.NotAttacker,
  notAtAll: Scenes.NotAtAll,
  numbers: Scenes.Numbers,
  samples: Scenes.Samples,
  limits: Scenes.Limits,
  end: Scenes.End,
};

/** Scenes with their start and end frames, in the timing table's order. */
const CUT_ORDER = Object.keys(CUT) as (keyof typeof CUT)[];
const SPANS = CUT_ORDER.slice(0, -1).map((id, i) => ({ id: id as SceneId, start: frameOf(CUT[id]), end: frameOf(CUT[CUT_ORDER[i + 1]]) }));

/** `withEffects` picks the master or the music-only cut, rendered side by side for the owner to choose by ear. */
export const Film: React.FC<{ withEffects: boolean }> = ({ withEffects }) => {
  const frame = useCurrentFrame();
  const span = SPANS.find((s) => frame >= s.start && frame < s.end);
  if (!span) throw new Error(`frame ${frame} is outside every scene`);
  const Scene = SCENE_OF[span.id];
  return (
    <Stage>
      <Scene frame={frame} start={span.start} end={span.end} />
      <Music />
      {withEffects ? <Effects /> : null}
    </Stage>
  );
};
