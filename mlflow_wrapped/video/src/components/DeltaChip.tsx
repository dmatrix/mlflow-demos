import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { COLORS } from "../theme";

/**
 * A year-over-year delta, as a badge.
 *
 * Colour is the reserved status-good green, per the stat-tile contract: a delta's
 * colour is direction x whether up is good. The arrow is NOT decoration -- green
 * sits only ΔE 5.7 from the brand blue under tritanopia, so the shape and the "%"
 * are what make the meaning survive colour-vision deficiency. Do not remove them
 * to tidy the layout.
 *
 * The triangle is inline SVG rather than a "▲" glyph so it renders identically
 * regardless of which font the render host resolves.
 */
export const DeltaChip: React.FC<{
  /** Percentage, already signed-positive. */
  value: number;
  delay?: number;
  fontSize?: number;
}> = ({ value, delay = 0, fontSize = 92 }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const pop = spring({
    frame: frame - delay,
    fps,
    config: { damping: 13, mass: 0.6, stiffness: 110 },
  });

  const progress = interpolate(frame - delay - 6, [0, 40], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: (t) => 1 - Math.pow(1 - t, 3),
  });

  // Keep the source's precision. Rounding to an integer turned the downloads
  // delta of 57.8% into "58%" -- a small change, but it restates a published
  // figure, and the pullers deliberately carry one decimal where the input has
  // one (GitHub's YoY is a whole number, PyPI's is not).
  const decimals = Number.isInteger(value) ? 0 : 1;
  const shown = (value * progress).toFixed(decimals);

  const arrow = fontSize * 0.52;

  return (
    <div
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: fontSize * 0.26,
        padding: `${fontSize * 0.2}px ${fontSize * 0.34}px`,
        borderRadius: fontSize * 0.26,
        // Translucent wash rather than a solid fill, so the green text keeps its
        // validated 5.19:1 against the surface instead of sitting on green.
        backgroundColor: "rgba(12,163,12,0.15)",
        transform: `scale(${Math.max(pop, 0)})`,
        transformOrigin: "left center",
      }}
    >
      <svg width={arrow} height={arrow} viewBox="0 0 24 24">
        <path d="M12 3 L22 20 L2 20 Z" fill={COLORS.statusGood} />
      </svg>
      <span
        style={{
          fontSize,
          fontWeight: 800,
          color: COLORS.statusGood,
          letterSpacing: -2,
          lineHeight: 1,
          fontVariantNumeric: "tabular-nums",
        }}
      >
        {shown}%
      </span>
    </div>
  );
};
