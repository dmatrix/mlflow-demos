import React from "react";
import { interpolate, useCurrentFrame } from "remotion";
import { COLORS, MARKS, withCommas } from "../theme";

/**
 * Two series per row: this year, and all time.
 *
 * Two series means a legend is mandatory -- identity must never rest on colour
 * alone -- and both are also directly labelled. The pair (#0194E2, #c98500)
 * validated at ΔE 29.8 normal vision and 25.8 under protanopia.
 *
 * One axis only. "This year" and "all time" are the same measure on the same
 * scale, so they share one baseline; a second axis would be the dual-axis
 * anti-pattern.
 */
export const TwoSeriesRows: React.FC<{
  rows: { label: string; year: number; all_time: number }[];
  yearLabel: string;
}> = ({ rows, yearLabel }) => {
  const frame = useCurrentFrame();
  const max = Math.max(...rows.map((r) => r.all_time), 1);
  const barH = Math.round(MARKS.barMaxThickness * 0.3);

  return (
    <div>
      {/* legend -- always present at two series */}
      <div style={{ display: "flex", gap: 40, marginBottom: 36 }}>
        {[
          { c: COLORS.brand, t: yearLabel },
          { c: COLORS.amber, t: "all time" },
        ].map((l) => (
          <div key={l.t} style={{ display: "flex", alignItems: "center", gap: 14 }}>
            <div
              style={{
                width: 30,
                height: 30,
                borderRadius: 8,
                backgroundColor: l.c,
              }}
            />
            <span style={{ fontSize: 32, color: COLORS.textSecondary }}>{l.t}</span>
          </div>
        ))}
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 30 }}>
        {rows.map((r, i) => {
          const grow = interpolate(frame, [14 + i * 8, 52 + i * 8], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
            easing: (t) => 1 - Math.pow(1 - t, 3),
          });
          return (
            <div key={r.label} style={{ opacity: grow }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "baseline",
                  marginBottom: 10,
                }}
              >
                <span style={{ fontSize: 36, fontWeight: 600 }}>{r.label}</span>
                <span style={{ fontSize: 32, fontVariantNumeric: "tabular-nums" }}>
                  <span style={{ color: COLORS.brand, fontWeight: 700 }}>
                    {withCommas(r.year)}
                  </span>
                  <span style={{ color: COLORS.textMuted }}> / </span>
                  <span style={{ color: COLORS.amber, fontWeight: 700 }}>
                    {withCommas(r.all_time)}
                  </span>
                </span>
              </div>
              {/* all-time bar behind, this-year bar in front, sharing one baseline.
                  A surface-coloured gap, not a stroke, keeps them apart. */}
              <div style={{ position: "relative", height: barH * 2 + MARKS.surfaceGap }}>
                <div
                  style={{
                    position: "absolute",
                    top: 0,
                    height: barH,
                    width: `${(r.year / max) * 100 * grow}%`,
                    backgroundColor: COLORS.brand,
                    borderRadius: MARKS.barRadius,
                  }}
                />
                <div
                  style={{
                    position: "absolute",
                    top: barH + MARKS.surfaceGap,
                    height: barH,
                    width: `${(r.all_time / max) * 100 * grow}%`,
                    backgroundColor: COLORS.amber,
                    borderRadius: MARKS.barRadius,
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
