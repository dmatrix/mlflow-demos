import React from "react";
import { interpolate, useCurrentFrame } from "remotion";
import { COLORS, MARKS, SEQ_LOW_TO_HIGH } from "../theme";

/**
 * 24-hour commit histogram, in each author's own timezone.
 *
 * Here colour carries magnitude, so it is a sequential one-hue ramp -- not
 * categorical. The ramp runs dark -> bright as the count rises, which is the
 * inverse of a light-surface ramp: the step nearest the surface has to mean
 * "near zero". Flip it and the 4am lull would be the loudest thing on screen.
 */
export const HourHistogram: React.FC<{
  hours: Record<string, number>;
  height?: number;
}> = ({ hours, height = 540 }) => {
  const frame = useCurrentFrame();
  const values = Array.from({ length: 24 }, (_, h) => hours[String(h)] ?? 0);
  const max = Math.max(...values, 1);

  const band = (1080 - 172) / 24;
  const barWidth = Math.min(MARKS.barMaxThickness, band - MARKS.surfaceGap);

  const rampColor = (v: number) => {
    const t = v / max;
    const idx = Math.min(
      SEQ_LOW_TO_HIGH.length - 1,
      Math.floor(t * SEQ_LOW_TO_HIGH.length),
    );
    return SEQ_LOW_TO_HIGH[idx];
  };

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
        {values.map((v, h) => {
          const grow = interpolate(frame, [12 + h * 3, 42 + h * 3], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
            easing: (t) => 1 - Math.pow(1 - t, 3),
          });
          return (
            <div
              key={h}
              style={{
                width: band,
                display: "flex",
                justifyContent: "center",
                alignItems: "flex-end",
              }}
            >
              <div
                style={{
                  width: barWidth,
                  height: Math.max((v / max) * (height - 40) * grow, 0),
                  backgroundColor: rampColor(v),
                  borderTopLeftRadius: MARKS.barRadius,
                  borderTopRightRadius: MARKS.barRadius,
                }}
              />
            </div>
          );
        })}
      </div>
      <div style={{ display: "flex", justifyContent: "space-between", marginTop: 16 }}>
        {values.map((_, h) => (
          <div
            key={h}
            style={{
              width: band,
              textAlign: "center",
              fontSize: 20,
              color: h % 6 === 0 ? COLORS.textSecondary : "transparent",
            }}
          >
            {String(h).padStart(2, "0")}
          </div>
        ))}
      </div>
    </div>
  );
};
