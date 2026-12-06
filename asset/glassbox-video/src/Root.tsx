import React from "react";
import { Composition } from "remotion";
import { Film } from "./film/Film";
import { FILM_FRAMES, FPS } from "./film/timing";
import { STILLS } from "./stills-list";

export const Root: React.FC = () => (
  <>
    <Composition id="GlassboxDemo" component={Film} defaultProps={{ withEffects: true }} width={1920} height={1080} fps={FPS} durationInFrames={FILM_FRAMES} />
    <Composition id="GlassboxDemo-NoSfx" component={Film} defaultProps={{ withEffects: false }} width={1920} height={1080} fps={FPS} durationInFrames={FILM_FRAMES} />
    {STILLS.map((still) => (
      <Composition key={still.id} id={still.id} component={still.component} width={1920} height={1080} fps={FPS} durationInFrames={1} />
    ))}
  </>
);
