import React from "react";
import { interpolate, useCurrentFrame } from "remotion";
import { COLORS, MARKS, withCommas } from "../theme";

/**
 * Horizontal ranked bars with a label per row -- people, installers, anything ranked.
 *
 * Every row is directly labelled, so colour carries no identity here -- one hue
 * for all bars is correct, and a legend would be meaningless.
 */
export const RankedRows: React.FC<{
  rows: { label: string; count: number }[];
  unit?: string;
}> = ({ rows, unit = "" }) => {
  const frame = useCurrentFrame();
  const max = Math.max(...rows.map((r) => r.count), 1);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 34 }}>
      {rows.map((r, i) => {
        const grow = interpolate(frame, [14 + i * 9, 54 + i * 9], [0, 1], {
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
          easing: (t) => 1 - Math.pow(1 - t, 3),
        });
        return (
          <div key={r.label}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "baseline",
                marginBottom: 12,
                opacity: grow,
              }}
            >
              <span style={{ fontSize: 42, fontWeight: 600 }}>{r.label}</span>
              <span
                style={{
                  fontSize: 40,
                  fontWeight: 700,
                  color: COLORS.brand,
                  fontVariantNumeric: "tabular-nums",
                }}
              >
                {withCommas(r.count)}
                {unit ? <span style={{ fontSize: 28, color: COLORS.textSecondary }}> {unit}</span> : null}
              </span>
            </div>
            <div
              style={{
                height: Math.round(MARKS.barMaxThickness * 0.34),
                width: "100%",
                backgroundColor: COLORS.grid,
                borderRadius: MARKS.barRadius,
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  height: "100%",
                  width: `${(r.count / max) * 100 * grow}%`,
                  backgroundColor: COLORS.brand,
                  borderTopRightRadius: MARKS.barRadius,
                  borderBottomRightRadius: MARKS.barRadius,
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
};
