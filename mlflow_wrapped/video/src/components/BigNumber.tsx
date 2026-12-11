import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { COLORS, compactLockedTo, withCommas } from "../theme";

/**
 * Hero number that counts up.
 *
 * The count-up is eased, not linear: it covers most of the distance early and
 * settles, which reads as a number arriving rather than a slot machine. The final
 * frame always shows the exact value -- never a rounded approximation, since the
 * whole point of these scenes is the real figure.
 */
export const BigNumber: React.FC<{
  value: number;
  label: string;
  sublabel?: string;
  color?: string;
  size?: number;
  delay?: number;
  suffix?: string;
  /**
   * Render the counting value compacted (1.2B) instead of fully punctuated.
   *
   * Needed past ~10 digits: 1,246,383,032 at the default size runs off the
   * right edge of a 1080px frame. Compacting keeps the count-up animation while
   * fitting, and the exact figure stays in the fact sheet.
   *
   * The unit is locked to the destination value, so the number does not walk
   * through commas -> K -> M -> B as it counts.
   */
  compactValue?: boolean;
}> = ({
  value,
  label,
  sublabel,
  color = COLORS.brand,
  size = 230,
  delay = 0,
  suffix = "",
  compactValue = false,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const progress = interpolate(frame - delay, [0, 52], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: (t) => 1 - Math.pow(1 - t, 3),
  });
  const shown = Math.round(value * progress);

  const pop = spring({
    frame: frame - delay,
    fps,
    config: { damping: 190, mass: 0.7 },
  });

  return (
    <div style={{ transform: `scale(${0.94 + pop * 0.06})`, transformOrigin: "left" }}>
      <div
        style={{
          fontSize: size,
          fontWeight: 800,
          lineHeight: 1,
          color,
          letterSpacing: -6,
          fontVariantNumeric: "tabular-nums",
        }}
      >
        {compactValue ? compactLockedTo(shown, value) : withCommas(shown)}
        {suffix}
      </div>
      <div
        style={{
          fontSize: 50,
          fontWeight: 600,
          color: COLORS.textPrimary,
          marginTop: 22,
        }}
      >
        {label}
      </div>
      {sublabel ? (
        <div style={{ fontSize: 36, color: COLORS.textSecondary, marginTop: 14 }}>
          {sublabel}
        </div>
      ) : null}
    </div>
  );
};
