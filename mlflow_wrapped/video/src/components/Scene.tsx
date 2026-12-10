import React from "react";
import { interpolate, useCurrentFrame, useVideoConfig } from "remotion";
import { COLORS } from "../theme";
import { Logo } from "./Logo";

/**
 * Scene frame: consistent padding, an eyebrow label, and a gentle fade/rise on
 * entry and a fade on exit so cuts never hard-pop.
 */
export const Scene: React.FC<{
  eyebrow?: string;
  title?: string;
  children: React.ReactNode;
}> = ({ eyebrow, title, children }) => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();

  const enter = interpolate(frame, [0, 18], [0, 1], {
    extrapolateRight: "clamp",
  });
  const exit = interpolate(
    frame,
    [durationInFrames - 14, durationInFrames],
    [1, 0],
    { extrapolateLeft: "clamp" },
  );
  const rise = interpolate(frame, [0, 22], [26, 0], {
    extrapolateRight: "clamp",
  });

  return (
    <div
      style={{
        position: "absolute",
        inset: 0,
        display: "flex",
        flexDirection: "column",
        justifyContent: "center",
        padding: "0 86px",
        opacity: Math.min(enter, exit),
        transform: `translateY(${rise}px)`,
      }}
    >
      {/* Brand watermark. Absolute, so adding it cannot reflow a scene's content. */}
      <Logo width={184} opacity={0.42} />
      <div style={{ height: 54 }} />
      {eyebrow ? (
        <div
          style={{
            fontSize: 34,
            letterSpacing: 6,
            textTransform: "uppercase",
            color: COLORS.brand,
            fontWeight: 700,
            marginBottom: 20,
          }}
        >
          {eyebrow}
        </div>
      ) : null}
      {title ? (
        <div
          style={{
            fontSize: 62,
            lineHeight: 1.1,
            fontWeight: 700,
            color: COLORS.textPrimary,
            marginBottom: 54,
          }}
        >
          {title}
        </div>
      ) : null}
      {children}
    </div>
  );
};
