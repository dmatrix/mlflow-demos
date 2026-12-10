import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { GitHubStar } from "./GitHubStar";
import { COLORS, compactLockedTo } from "../theme";

/**
 * One star, then the count -- GitHub's own star-button idiom.
 *
 * A single star is the right number because that is what GitHub itself shows
 * beside a repo's count. It also sidesteps a misread that a row of stars cannot:
 * five same-size stars in a line read as a 5-star *rating*, which is a different
 * claim from "29.2K people starred this". An earlier version scattered several
 * stars into a constellation to dodge that; one star removes the problem instead
 * of working around it.
 *
 * Animated vector rather than a GIF: a GIF is capped at 256 colours and bands
 * visibly against this video's dark gradient, softens when scaled to 1080px, and
 * would be a third-party asset needing its own licence check. This is GitHub's
 * glyph (Octicons, MIT) drawn at full resolution.
 */
export const StarCount: React.FC<{
  value: number;
  label: string;
  starSize?: number;
  fontSize?: number;
  delay?: number;
}> = ({ value, label, starSize = 132, fontSize = 168, delay = 0 }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // The star lands with a bit of overshoot, then settles.
  const pop = spring({
    frame: frame - delay,
    fps,
    config: { damping: 10, mass: 0.5, stiffness: 115 },
  });

  const count = interpolate(frame - delay - 10, [0, 52], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: (t) => 1 - Math.pow(1 - t, 3),
  });

  const glow = interpolate(frame - delay, [0, 34], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  // A slow, shallow shimmer. Kept subtle -- a blinking star on a sign-off card
  // pulls the eye away from the thank-you line underneath.
  const shimmer = 1 - 0.08 * Math.abs(Math.sin((frame - delay) / 26));

  return (
    <div style={{ position: "relative", display: "flex", flexDirection: "column", alignItems: "center" }}>
      <div
        style={{
          position: "absolute",
          left: "50%",
          top: "42%",
          width: 620,
          height: 340,
          transform: "translate(-50%, -50%)",
          background:
            "radial-gradient(closest-side, rgba(201,133,0,0.20), transparent 70%)",
          opacity: glow,
        }}
      />
      <div style={{ display: "flex", alignItems: "center", gap: 36 }}>
        <div
          style={{
            transform: `scale(${Math.max(pop, 0)}) rotate(${(1 - pop) * -50}deg)`,
          }}
        >
          <GitHubStar size={starSize} color={COLORS.amber} opacity={shimmer} />
        </div>
        <div
          style={{
            fontSize,
            fontWeight: 800,
            color: COLORS.amber,
            letterSpacing: -4,
            lineHeight: 1,
            fontVariantNumeric: "tabular-nums",
          }}
        >
          {compactLockedTo(Math.round(value * count), value)}
        </div>
      </div>
      <div
        style={{
          fontSize: 40,
          color: COLORS.textSecondary,
          marginTop: 26,
        }}
      >
        {label}
      </div>
    </div>
  );
};
