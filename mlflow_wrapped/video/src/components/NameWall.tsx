import React from "react";
import { interpolate, useCurrentFrame } from "remotion";
import { COLORS } from "../theme";

/**
 * Contributor handles fading in as a block -- a texture of names, not a list to read.
 *
 * No max-height clip here on purpose. An earlier version capped the block at 900px
 * and sliced the last row of chips through the middle, which reads as a rendering
 * bug rather than a design. The wall size is limited at the data end instead
 * (FIRST_TIMER_WALL in build_wrapped.py), so whatever arrives is whatever fits.
 */
export const NameWall: React.FC<{ names: string[]; total: number }> = ({
  names,
  total,
}) => {
  const frame = useCurrentFrame();
  return (
    <div>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "16px 20px",
        }}
      >
        {names.map((n, i) => {
          const o = interpolate(frame, [6 + i * 2, 26 + i * 2], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          });
          return (
            <span
              key={n}
              style={{
                fontSize: 32,
                color: COLORS.textSecondary,
                opacity: o,
                backgroundColor: COLORS.surfaceLift,
                padding: "10px 20px",
                borderRadius: 14,
              }}
            >
              {n}
            </span>
          );
        })}
      </div>
      {total > names.length ? (
        <div
          style={{
            marginTop: 34,
            fontSize: 38,
            color: COLORS.brand,
            fontWeight: 700,
            opacity: interpolate(frame, [names.length * 2, names.length * 2 + 26], [0, 1], {
              extrapolateLeft: "clamp",
              extrapolateRight: "clamp",
            }),
          }}
        >
          + {total - names.length} more
        </div>
      ) : null}
    </div>
  );
};
