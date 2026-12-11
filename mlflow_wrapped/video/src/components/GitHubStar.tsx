import React from "react";

/**
 * GitHub's own star glyph.
 *
 * Path data is copied verbatim from `public/brand/github-star-fill-24.svg`
 * (primer/octicons `star-fill-24`, MIT) by a script -- it was never retyped. The
 * original file stays in public/brand/ for provenance; this component exists only
 * because an <Img> cannot be recoloured, and the star needs to take a fill from
 * the palette.
 */
export const GitHubStar: React.FC<{
  size: number;
  color: string;
  opacity?: number;
}> = ({ size, color, opacity = 1 }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 24 24"
    xmlns="http://www.w3.org/2000/svg"
    style={{ opacity, display: "block" }}
  >
    <path d="m12.672.668 3.059 6.197 6.838.993a.75.75 0 0 1 .416 1.28l-4.948 4.823 1.168 6.812a.75.75 0 0 1-1.088.79L12 18.347l-6.116 3.216a.75.75 0 0 1-1.088-.791l1.168-6.811-4.948-4.823a.749.749 0 0 1 .416-1.279l6.838-.994L11.327.668a.75.75 0 0 1 1.345 0Z" fill={color} />
  </svg>
);
