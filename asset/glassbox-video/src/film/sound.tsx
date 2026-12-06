// The cut's sound: the owner's CC0 track from frame 0, faded out by the last frame, and the few
// synthesized effects (tools/audio/make-sfx.py) on their beats.

import React from "react";
import { Html5Audio, interpolate, Sequence, staticFile } from "remotion";
import { FILM_FRAMES, frameOf, MUSIC_FADE_FRAMES, SFX } from "./timing";

/** The track measures -0.1 dBTP; -2.5 dB of gain leaves room for the AAC encode and the effects under -1 dBTP. */
const MUSIC_GAIN = 0.75;

const musicVolume = (frame: number): number =>
  MUSIC_GAIN * interpolate(frame, [FILM_FRAMES - MUSIC_FADE_FRAMES, FILM_FRAMES - 1], [1, 0], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });

export const Music: React.FC = () => <Html5Audio src={staticFile("audio/music.mp3")} volume={musicVolume} />;

export const Effects: React.FC = () => (
  <>
    {SFX.map((effect) => (
      <Sequence key={`${effect.name}-${effect.beat}`} from={frameOf(effect.beat)} layout="none">
        <Html5Audio src={staticFile(`sfx/${effect.name}.wav`)} />
      </Sequence>
    ))}
  </>
);
