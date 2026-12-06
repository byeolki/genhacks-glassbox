// Easing and the flat camera, adapted from the film-style template (clock.ts, camera.tsx).

import { Easing, interpolate } from "remotion";

const clamp = { extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;
export const EASE = {
  /** A camera that starts and stops like a heavy head. */
  move: Easing.bezier(0.45, 0, 0.15, 1),
  /** Leaves at once and settles long. */
  land: Easing.bezier(0.16, 1, 0.3, 1),
  even: Easing.bezier(0.37, 0, 0.63, 1),
  /** Speeds up into a cut. */
  into: Easing.bezier(0.55, 0, 1, 0.45),
} as const;
export type Ease = keyof typeof EASE;
export const ramp = (frame: number, from: number, to: number, ease: Ease = "even"): number => EASE[ease](interpolate(frame, [from, to], [0, 1], clamp));
export const mix = (a: number, b: number, p: number): number => a + (b - a) * p;

/** Which point of the stage (1920x1080 still coordinates) stands at the frame's middle, and its scale. */
export type Cam = { x: number; y: number; s: number };
export type CamKey = Cam & { at: number; ease?: Ease };
export const HOME: Cam = { x: 960, y: 540, s: 1 };

export const camAt = (keys: readonly CamKey[], frame: number): Cam => {
  const last = keys[keys.length - 1];
  if (frame <= keys[0].at) return keys[0];
  if (frame >= last.at) return last;
  const i = keys.findIndex((k) => k.at > frame);
  const [a, b] = [keys[i - 1], keys[i]];
  const p = EASE[b.ease ?? "move"]((frame - a.at) / (b.at - a.at));
  const s = a.s * Math.pow(b.s / a.s, p);
  // Panning in step with the scale's reciprocal holds one point of the frame fixed through a zoom.
  const q = Math.abs(b.s / a.s - 1) < 0.02 ? p : (1 / a.s - 1 / s) / (1 / a.s - 1 / b.s);
  return { x: mix(a.x, b.x, q), y: mix(a.y, b.y, q), s };
};
