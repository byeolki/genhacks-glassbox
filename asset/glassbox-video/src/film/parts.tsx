// The moving pieces every scene shares: the camera layer, an entrance, and a caption that rises in.

import React from "react";
import { Caption } from "../parts";
import { camAt, EASE, ramp, type Cam, type CamKey } from "./motion";

/** Total drift a scene may add, so a long hold never pushes its layout off the frame. */
const MAX_DRIFT = 0.04;
/** About 0.02 % a frame (film-style), slower in long scenes. */
const DRIFT_PER_FRAME = 0.0002;
const ENTRY_FRAMES = 20;
const ENTRY_SCALE = 0.015;
const EXIT_FRAMES = 8;
const EXIT_SCALE = 0.02;

/** The scene's camera on top of its keys: it leaves the cut at speed, drifts during holds, and speeds up into the next cut. */
const sceneCam = (keys: readonly CamKey[], frame: number, start: number, end: number): Cam => {
  const cam = camAt(keys, frame);
  const drift = Math.min(DRIFT_PER_FRAME, MAX_DRIFT / (end - start));
  const entry = 1 + ENTRY_SCALE * (1 - ramp(frame, start, start + ENTRY_FRAMES, "land"));
  const exit = 1 + EXIT_SCALE * EASE.into(Math.max(0, (frame - (end - EXIT_FRAMES)) / EXIT_FRAMES));
  return { ...cam, s: cam.s * Math.exp(drift * (frame - start)) * entry * exit };
};

/** Children laid out in still coordinates, moved only by the camera so text never re-lays out mid-move. */
export const Camera: React.FC<{ frame: number; start: number; end: number; keys: readonly CamKey[]; children: React.ReactNode }> = ({ frame, start, end, keys, children }) => {
  const cam = sceneCam(keys, frame, start, end);
  return (
    <div style={{ position: "absolute", left: 0, top: 0, width: 1920, height: 1080, transformOrigin: "0 0", transform: `translate(960px, 540px) rotate(0.003deg) scale(${cam.s}) translate(${-cam.x}px, ${-cam.y}px)` }}>{children}</div>
  );
};

const RISE = 28;
const APPEAR_FRAMES = 18;
const SLIDE_FRAMES = 24;
/** A layer that slides down from `offset` px above its place, from behind what is drawn after it. */
export const SlideOut: React.FC<{ frame: number; at: number; offset: number; children: React.ReactNode }> = ({ frame, at, offset, children }) => {
  const p = ramp(frame, at, at + SLIDE_FRAMES, "land");
  if (p <= 0) return null;
  return <div style={{ position: "absolute", inset: 0, opacity: Math.min(1, p * 2), transform: `translateY(${(-offset * (1 - p)).toFixed(3)}px)` }}>{children}</div>;
};

/** An arrival: rises a little and fades in from `at`; `preroll` frames are spent before it so a cut frame is never empty. */
export const Appear: React.FC<{ frame: number; at: number; preroll?: number; children: React.ReactNode }> = ({ frame, at, preroll = 0, children }) => {
  const here = ramp(frame, at - preroll, at - preroll + APPEAR_FRAMES, "land");
  if (here <= 0) return null;
  return <div style={{ position: "absolute", inset: 0, opacity: here, transform: `translateY(${((1 - here) * RISE).toFixed(3)}px)` }}>{children}</div>;
};

const CAPTION_IN = 16;
const CAPTION_OUT = 9;
const CAPTION_RISE = 0.16;
type WordsTiming = { frame: number; at: number; until: number; size: number; preroll?: number };
/** Fade and rise for words: in over 16 frames by 0.16 x size, out over 9; `until` is where it starts to leave. Null while off. */
const wordsStyle = ({ frame, at, until, size, preroll = 0 }: WordsTiming): React.CSSProperties | null => {
  const from = at - preroll;
  if (frame < from || frame >= until + CAPTION_OUT) return null;
  const here = ramp(frame, from, from + CAPTION_IN, "land");
  const gone = ramp(frame, until, until + CAPTION_OUT, "even");
  return { opacity: here * (1 - gone), transform: `translateY(${((1 - here) * size * CAPTION_RISE).toFixed(3)}px)` };
};

/** Words laid out absolutely on the stage. */
export const Words: React.FC<WordsTiming & { children: React.ReactNode }> = ({ children, ...timing }) => {
  const style = wordsStyle(timing);
  return style ? <div style={{ position: "absolute", inset: 0, ...style }}>{children}</div> : null;
};

/** Words inside a line of text or a row, where an absolute layer would break the layout. */
export const InlineWords: React.FC<WordsTiming & { children: React.ReactNode }> = ({ children, ...timing }) => {
  const style = wordsStyle(timing);
  return style ? <div style={{ display: "inline-block", ...style }}>{children}</div> : null;
};

/** Frames a caption takes to leave, so a swap starts leaving this long before the next one arrives. */
export const WORDS_OUT_FRAMES = CAPTION_OUT;

/** A caption from the stills, animated in and out. */
export const FilmCaption: React.FC<{ frame: number; at: number; until: number; preroll?: number; x: number; y: number; size: number; align?: "left" | "center" | "right"; lines: readonly string[] }> = ({ frame, at, until, preroll, ...caption }) => (
  <Words frame={frame} at={at} until={until} preroll={preroll} size={caption.size}>
    <Caption {...caption} />
  </Words>
);
