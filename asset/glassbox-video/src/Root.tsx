import React from "react";
import { Composition } from "remotion";
import { STILLS } from "./stills-list";

export const Root: React.FC = () => (
  <>
    {STILLS.map((still) => (
      <Composition key={still.id} id={still.id} component={still.component} width={1920} height={1080} fps={30} durationInFrames={1} />
    ))}
  </>
);
