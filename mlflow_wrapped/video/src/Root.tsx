import React from "react";
import { Composition } from "remotion";
import { Wrapped, TOTAL_FRAMES } from "./Wrapped";
import { DEFAULT_DATA } from "./data";
import { FPS, HEIGHT, WIDTH } from "./theme";

/**
 * defaultProps carry the checked-in payload, so `remotion studio` and a bare
 * `remotion render` both work with no arguments. To render a different year:
 *
 *   npx remotion render Wrapped out/2027.mp4 --props=../stats/out/wrapped-2027.json
 *
 * Remotion shallow-merges input props over defaultProps, and `data` is the only
 * top-level prop, so a props file must be the payload wrapped as {"data": {...}}.
 * Use the `--props` form in the README, which does that wrapping for you.
 */
export const RemotionRoot: React.FC = () => (
  <>
    <Composition
      id="Wrapped"
      component={Wrapped}
      durationInFrames={TOTAL_FRAMES}
      fps={FPS}
      width={WIDTH}
      height={HEIGHT}
      defaultProps={{ data: DEFAULT_DATA }}
    />
  </>
);
