// The film-style pieces the stills share: the white stage, a caption, and a window that shows
// a crop of a real UI capture. Adapted from the film-style template (parts.tsx, mac.tsx).

import React from "react";
import { Img, staticFile } from "remotion";
import captures from "../public/captures/captures.json";

export const SYSTEM = '-apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif';
export const INK = "#1d1d1f";
export const MUTED = "#6e6e73";
/** The UI's own page colour (`--paper` in ui/src/glassbox_ui/static/app.css), so a crop's margin meets the window seamlessly. */
const UI_PAPER = "#f6f7f8";
const WINDOW_RADIUS = 14;

export const Stage: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <div style={{ position: "absolute", inset: 0, overflow: "hidden", background: "linear-gradient(180deg, #ffffff 0%, #fbfbfc 55%, #f5f5f7 100%)", fontFamily: SYSTEM, WebkitFontSmoothing: "antialiased" }}>{children}</div>
);

type Align = "left" | "center" | "right";
/** A caption line block; `x` is its left edge, centre or right edge by `align`, `y` the top of its first line. */
export const Caption: React.FC<{ x: number; y: number; size: number; align?: Align; lines: readonly string[] }> = ({ x, y, size, align = "left", lines }) => (
  <div
    style={{
      position: "absolute",
      top: y,
      left: align === "left" ? x : align === "center" ? x - 960 : undefined,
      right: align === "right" ? 1920 - x : undefined,
      width: align === "center" ? 1920 : undefined,
      textAlign: align,
      fontWeight: 600,
      fontSize: size,
      lineHeight: 1.12,
      letterSpacing: "-0.025em",
      color: INK,
      whiteSpace: "nowrap",
    }}
  >
    {lines.map((line) => (
      <div key={line}>{line}</div>
    ))}
  </div>
);

type CaptureName = (typeof captures)[number]["name"];
const cssSize = (name: CaptureName) => {
  const shot = captures.find((c) => c.name === name);
  if (!shot) throw new Error(`no capture named ${name}`);
  return { w: shot.clipCssPx.width, h: shot.clipCssPx.height };
};

/** A part of one capture, in the capture's css px; the whole capture when `region` is left out. */
export type Piece = { name: CaptureName; region?: { x: number; y: number; w: number; h: number } };
const regionOf = (piece: Piece) => piece.region ?? { x: 0, y: 0, ...cssSize(piece.name) };

/** Two neutral shadows (template `Win`): a close one that says it stands, a wide one that says how far. */
const WINDOW_SHADOW = "0 0 0 0.5px rgba(0,0,0,0.16), 0 1.5px 5px rgba(0,0,0,0.07), 0 9px 22px rgba(0,0,0,0.10), 0 34px 80px rgba(0,0,0,0.13)";

/** Real UI captures stacked top to bottom in one window, `scale` film px per UI css px. */
export const Window: React.FC<{ x: number; y: number; scale: number; pieces: readonly Piece[] }> = ({ x, y, scale, pieces }) => {
  const regions = pieces.map(regionOf);
  const width = Math.max(...regions.map((r) => r.w)) * scale;
  const height = regions.reduce((sum, r) => sum + r.h, 0) * scale;
  let top = 0;
  return (
    <div style={{ position: "absolute", left: x, top: y, width, height, borderRadius: WINDOW_RADIUS, boxShadow: WINDOW_SHADOW }}>
      <div style={{ position: "absolute", inset: 0, borderRadius: WINDOW_RADIUS, overflow: "hidden", background: UI_PAPER }}>
        {pieces.map((piece, i) => {
          const region = regions[i];
          const full = cssSize(piece.name);
          const box = (
            <div key={piece.name} style={{ position: "absolute", left: 0, top, width: region.w * scale, height: region.h * scale, overflow: "hidden" }}>
              <Img src={staticFile(`captures/${piece.name}.png`)} style={{ position: "absolute", left: -region.x * scale, top: -region.y * scale, width: full.w * scale, height: full.h * scale }} />
            </div>
          );
          top += region.h * scale;
          return box;
        })}
      </div>
    </div>
  );
};
