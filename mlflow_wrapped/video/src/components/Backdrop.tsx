import React from "react";
import { useCurrentFrame } from "remotion";
import { COLORS, FONT_STACK, HEIGHT, WIDTH } from "../theme";

/**
 * Shared background: flat dark surface plus a very slow radial drift.
 *
 * Deliberately low-contrast. The glow must never approach the 3:1 the marks hold
 * against the surface, or it starts competing with the data.
 */
export const Backdrop: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const frame = useCurrentFrame();
  const drift = Math.sin(frame / 160) * 60;

  return (
    <div
      style={{
        width: WIDTH,
        height: HEIGHT,
        backgroundColor: COLORS.surface,
        fontFamily: FONT_STACK,
        color: COLORS.textPrimary,
        overflow: "hidden",
        position: "relative",
      }}
    >
      {/* Two drifting glows in the logo's own two tones -- #0194E2 and #43C9ED.
          Kept far below the 3:1 the marks hold against the surface, so the
          background never competes with a value. */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          background: `radial-gradient(900px 900px at ${540 + drift}px ${
            520 - drift
          }px, rgba(1,148,226,0.18), transparent 70%)`,
        }}
      />
      <div
        style={{
          position: "absolute",
          inset: 0,
          background: `radial-gradient(640px 640px at ${720 - drift}px ${
            1480 + drift
          }px, rgba(67,201,237,0.10), transparent 72%)`,
        }}
      />
      <div style={{ position: "absolute", inset: 0 }}>{children}</div>
    </div>
  );
};
