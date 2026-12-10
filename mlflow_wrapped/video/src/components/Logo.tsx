import React from "react";
import { Img, staticFile } from "remotion";

/**
 * The official MLflow lockup, loaded from public/brand/logo-white.svg.
 *
 * Deliberately an <Img> against the real asset rather than hand-written JSX
 * paths: retyping path data is a silent way to ship a subtly wrong logo, and the
 * white-wordmark variant is already the one made for dark backgrounds.
 *
 * Native aspect is 109x40.
 */
const ASPECT = 109 / 40;

export const Logo: React.FC<{ width: number; opacity?: number }> = ({
  width,
  opacity = 1,
}) => (
  <Img
    src={staticFile("brand/logo-white.svg")}
    style={{ width, height: width / ASPECT, opacity }}
  />
);

/** The mark alone, no wordmark. Square. */
export const LogoMark: React.FC<{ size: number; opacity?: number }> = ({
  size,
  opacity = 1,
}) => (
  <Img
    src={staticFile("brand/icon.svg")}
    style={{ width: size, height: size, opacity }}
  />
);
