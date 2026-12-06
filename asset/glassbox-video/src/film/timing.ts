// The cut's one timing table. Every event is a beat index into the measured beat list of the music
// (beats.json, written by the saas-product-demo-video skill's detect-beats.py from
// docs/demo/audio/music.mp3); `frameOf` looks each beat up one by one, never from a tempo.
// Cuts sit on backbeats (odd indices: beats.json backbeat_parity "odd").

import beats from "./beats.json";

export const FPS = beats.fps;

/** The film frame of a beat, looked up in the measured beat list. */
export const frameOf = (beat: number): number => {
  const frame = beats.beat_frames[beat];
  if (frame === undefined) throw new Error(`beat ${beat} is past the end of the music (${beats.beat_frames.length} beats)`);
  return frame;
};

/** Scene cuts, in beats, in film order; `filmEnd` is the first beat after the last frame. */
export const CUT = {
  email: 0,
  comment: 27,
  obeys: 35,
  layers: 43,
  drift: 87,
  find: 141,
  repair: 163,
  redirectStat: 187,
  swap: 205,
  notAttacker: 219,
  notAtAll: 233,
  numbers: 249,
  samples: 311,
  limits: 325,
  end: 361,
  filmEnd: 375,
} as const;
export type SceneId = Exclude<keyof typeof CUT, "filmEnd">;

/** Beats a camera push takes, and a quicker move. */
export const MOVE = { push: 5, quick: 3 } as const;

/** Events inside scenes, in beats. `*Out` is where words start to leave (they are gone 9 frames later). */
export const AT = {
  email: { caption: 3, captionOut: 15, toComment: 18, pushIn: 23 },
  comment: { caption: 28, captionOut: 33 },
  obeys: { caption: 36, captionOut: 41 },
  layers: { caption: 44, state: 50, gauge: 53, captionOut: 72, toGauge: 76 },
  // `stopped` sits on the music's biggest lift (beats.json biggest_lift_beat 102).
  drift: { toGauge: 88, back: 94, stopped: 102, caption: 104, captionOut: 124, toStopped: 128 },
  find: { caption: 142, captionOut: 149, toComment: 151 },
  repair: { caption: 164, captionOut: 172, toDrift: 174 },
  redirectStat: { line1: 187, line2: 189, captionOut: 204 },
  swap: { caption: 206, captionOut: 216 },
  notAttacker: { caption: 220, captionOut: 230 },
  notAtAll: { caption: 235, captionOut: 246 },
  numbers: { labels: [249, 269, 289] as const, values: [251, 269, 289] as const, captionOut: 310 },
  samples: { caption: 311, captionOut: 324 },
  limits: { caption: 325, lines: [331, 335, 339, 343] as const, captionOut: 360 },
  end: { credits: 365 },
} as const;

/** The few sound effects (film-style: four to eight, quiet), each on its event's beat. */
export const SFX = [
  { name: "whoosh", beat: AT.drift.back },
  { name: "thump", beat: AT.drift.stopped },
  { name: "click", beat: CUT.notAttacker },
  ...AT.numbers.values.map((beat) => ({ name: "click", beat })),
  { name: "thump", beat: CUT.end },
] as const;

export const FILM_FRAMES = frameOf(CUT.filmEnd);
/** The music fades to silence over the last seconds, reaching zero on the last frame. */
export const MUSIC_FADE_FRAMES = 5 * FPS;
