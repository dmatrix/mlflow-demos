import React from "react";
import { interpolate, useCurrentFrame } from "remotion";
import { COLORS, MARKS, withCommas } from "../theme";

/**
 * Single-series column chart -- PRs merged per month.
 *
 * Mark spec compliance:
 *  - one series, so NO legend: the scene title says what is plotted. A one-swatch
 *    legend box would just restate it.
 *  - bars capped at MARKS.barMaxThickness; whatever the band has left over stays
 *    as air rather than being filled.
 *  - 4px-equivalent radius on the data end only, square at the baseline.
 *  - a surface-coloured gap separates neighbours; no stroke is drawn around bars.
 *  - ONE direct label, on the peak. A number over every column goes unread.
 */
export const ColumnChart: React.FC<{
  data: Record<string, number>;
  highlightKey?: string | null;
  height?: number;
  /** Axis tick text. Defaults to the raw key; months pass a Jan..Dec formatter. */
  formatLabel?: (key: string) => string;
}> = ({ data, highlightKey, height = 620, formatLabel }) => {
  const frame = useCurrentFrame();
  const entries = Object.entries(data);
  const max = Math.max(...entries.map(([, v]) => v), 1);

  const band = (1080 - 172) / entries.length;
  const barWidth = Math.min(MARKS.barMaxThickness, band - MARKS.surfaceGap);

  return (
    <div style={{ width: "100%" }}>
      <div
        style={{
          height,
          display: "flex",
          alignItems: "flex-end",
          justifyContent: "space-between",
          position: "relative",
        }}
      >
        {/* recessive hairline baseline; no gridline stack competing with the bars */}
        <div
          style={{
            position: "absolute",
            left: 0,
            right: 0,
            bottom: 0,
            height: MARKS.gridHairline,
            backgroundColor: COLORS.grid,
          }}
        />
        {entries.map(([key, value], i) => {
          const grow = interpolate(
            frame,
            [10 + i * 4, 40 + i * 4],
            [0, 1],
            { extrapolateLeft: "clamp", extrapolateRight: "clamp",
              easing: (t) => 1 - Math.pow(1 - t, 3) },
          );
          const h = (value / max) * (height - 90) * grow;
          const isPeak = key === highlightKey;
          return (
            <div
              key={key}
              style={{
                width: band,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "flex-end",
              }}
            >
              {isPeak ? (
                <div
                  style={{
                    fontSize: 32,
                    fontWeight: 700,
                    color: COLORS.textPrimary,
                    marginBottom: 12,
                    opacity: grow,
                    fontVariantNumeric: "tabular-nums",
                  }}
                >
                  {withCommas(value)}
                </div>
              ) : null}
              <div
                style={{
                  width: barWidth,
                  height: Math.max(h, 0),
                  backgroundColor: COLORS.brand,
                  opacity: isPeak ? 1 : 0.62,
                  borderTopLeftRadius: MARKS.barRadius,
                  borderTopRightRadius: MARKS.barRadius,
                }}
              />
            </div>
          );
        })}
      </div>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          marginTop: 18,
        }}
      >
        {entries.map(([key]) => (
          <div
            key={key}
            style={{
              width: band,
              textAlign: "center",
              fontSize: 26,
              color: key === highlightKey ? COLORS.textPrimary : COLORS.textMuted,
              fontWeight: key === highlightKey ? 700 : 400,
            }}
          >
            {formatLabel ? formatLabel(key) : key}
          </div>
        ))}
      </div>
    </div>
  );
};
