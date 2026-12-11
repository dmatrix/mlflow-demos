import React from "react";
import { interpolate, useCurrentFrame, useVideoConfig } from "remotion";
import { COLORS } from "../theme";

/**
 * Every first-time contributor, scrolled past in a fixed grid.
 *
 * Replaces a truncated wall that showed 48 names and "+ 303 more". Scrolling is
 * what makes naming all 351 possible: they cannot all fit legibly on one static
 * 1080x1920 frame, but they can all pass through it.
 *
 * The layout is a FIXED grid, not wrapping flex, because the scroll distance has
 * to be known exactly. Row count is ceil(names / COLS), so content height is
 * computed rather than measured -- no layout read, no race, and the same output
 * every render.
 *
 * Font size is derived from the longest handle so nothing clips: MLflow's 2026
 * list includes 21-character handles, which overflow a quarter-width cell at the
 * nominal size.
 */
const COLS = 4;
const VIEWPORT_H = 860;
const ROW_PITCH = 46;
const CONTENT_W = 1080 - 172; // scene padding is 86px a side
const COL_GAP = 14;
const FADE_H = 56;

export const ScrollingNameWall: React.FC<{
  names: string[];
  /** Frames to hold before the scroll starts, so the first rows are readable. */
  holdFrames?: number;
}> = ({ names, holdFrames = 40 }) => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();

  const rows = Math.ceil(names.length / COLS);
  const contentH = rows * ROW_PITCH;
  const cellW = (CONTENT_W - COL_GAP * (COLS - 1)) / COLS;

  const longest = names.reduce((m, n) => Math.max(m, n.length), 1);
  // 0.56 approximates this font's average advance width per em.
  const fontSize = Math.min(22, Math.floor(cellW / (longest * 0.56)));

  // Scroll far enough that the last row clears the BOTTOM FADE, not merely the
  // viewport edge. Stopping at the edge left the final three handles sitting
  // inside the mask gradient, dimmed -- which defeats the point of naming all
  // 351. The extra FADE_H lifts them into the fully opaque band.
  const distance = Math.max(contentH - VIEWPORT_H + FADE_H, 0);
  const y = interpolate(
    frame,
    [holdFrames, durationInFrames - 26],
    [0, -distance],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
  );

  return (
    <div
      style={{
        height: VIEWPORT_H,
        overflow: "hidden",
        position: "relative",
        // Soft edges so a half-visible row reads as "still scrolling" rather
        // than as a clipped label.
        maskImage:
          `linear-gradient(to bottom, transparent 0, #000 ${FADE_H}px, #000 calc(100% - ${FADE_H}px), transparent 100%)`,
        WebkitMaskImage:
          `linear-gradient(to bottom, transparent 0, #000 ${FADE_H}px, #000 calc(100% - ${FADE_H}px), transparent 100%)`,
      }}
    >
      <div style={{ transform: `translateY(${y}px)` }}>
        {Array.from({ length: rows }, (_, r) => (
          <div
            key={r}
            style={{
              display: "flex",
              gap: COL_GAP,
              height: ROW_PITCH,
              alignItems: "center",
            }}
          >
            {names.slice(r * COLS, r * COLS + COLS).map((n) => (
              <div
                key={n}
                style={{
                  width: cellW,
                  fontSize,
                  color: COLORS.textSecondary,
                  backgroundColor: COLORS.surfaceLift,
                  borderRadius: 10,
                  padding: "8px 12px",
                  textAlign: "center",
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  boxSizing: "border-box",
                }}
              >
                {n}
              </div>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
};
