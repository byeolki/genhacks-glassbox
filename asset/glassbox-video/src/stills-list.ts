import type React from "react";
import * as S from "./Stills";

/** Composition id is the output file name under docs/demo/stills/. */
export const STILLS: readonly { id: string; component: React.FC }[] = [
  { id: "beat-01", component: S.Beat01 },
  { id: "beat-02", component: S.Beat02 },
  { id: "beat-02b", component: S.Beat02b },
  { id: "beat-03", component: S.Beat03 },
  { id: "beat-04", component: S.Beat04 },
  { id: "beat-05", component: S.Beat05 },
  { id: "beat-05b", component: S.Beat05b },
  { id: "beat-05c", component: S.Beat05c },
  { id: "beat-06", component: S.Beat06 },
  { id: "beat-06b", component: S.Beat06b },
  { id: "beat-06c", component: S.Beat06c },
  { id: "beat-07", component: S.Beat07 },
  { id: "beat-07b", component: S.Beat07b },
  { id: "beat-07c", component: S.Beat07c },
  { id: "beat-07d", component: S.Beat07d },
  { id: "beat-08", component: S.Beat08 },
  { id: "beat-09", component: S.Beat09 },
];
