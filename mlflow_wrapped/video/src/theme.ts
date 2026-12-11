/**
 * Palette and mark specs.
 *
 * Every colour here was run through the data-viz validator against the dark
 * surface below rather than picked by eye. Two results worth keeping in mind
 * before anyone "improves" these values:
 *
 *  1. MLflow's brand blue (#0194E2) and the generic chart blue #3987e5 sit
 *     ΔE 3.8 apart under normal vision -- indistinguishable. Never put both on
 *     screen as two different data series. Brand blue is THE blue here.
 *  2. The bar ramp is a single hue with monotone lightness and ΔL >= 0.06 between
 *     steps. A four-step version failed: #5598e7 and #3987e5 were ΔL 0.049 apart.
 *
 * Re-validate with the data-viz skill's validator if you change any of them:
 *   node scripts/validate_palette.js "#0194E2,#c98500" --mode dark --surface "#0E1420"
 */

export const COLORS = {
  surface: "#0E1420",
  surfaceLift: "#141D2E", // card/panel one step off surface
  grid: "#1C2636", // recessive hairline, one step off surface

  /** Brand blue, straight off the official logo. Hero numbers and single-series bars. */
  brand: "#0194E2",
  /**
   * The logo's cyan highlight. DECORATIVE ONLY -- never encodes data.
   *
   * It sits at OKLCH L 0.779, outside the 0.48-0.67 band a mark needs on a dark
   * surface, so as a series colour it outshouts every real value on screen. The
   * validator fails it on exactly that check while passing its CVD separation,
   * which is why it is tempting and wrong. Use it for the logo, title type and
   * the backdrop glow.
   */
  brandLight: "#43C9ED",
  /** Second series, only where two series share a chart. ΔE 29.8 from brand. */
  amber: "#c98500",

  /**
   * Status "good". RESERVED -- only a positive delta where up is good, never a
   * series colour. The data-viz status palette fixes it at #0ca30c in dark mode.
   *
   * It MUST ship with an icon and a label, never colour alone: against brand blue
   * it is a comfortable ΔE 28.1 under normal vision but only ΔE 5.7 under
   * tritanopia, below the floor. The up arrow and the "%" are what carry it.
   *
   * Amber would be the wrong choice for a positive delta -- it is the caution
   * hue, and this video already uses it for lines *removed*.
   */
  statusGood: "#0ca30c",

  textPrimary: "#F2F6FC",
  textSecondary: "#A8B6C8",
  textMuted: "#6B7C94",
} as const;

/**
 * Sequential ramp for the 24-hour histogram, where colour carries magnitude.
 *
 * Ordered low -> high. Note this is INVERTED relative to a light-surface ramp:
 * on a dark surface the step nearest the surface must mean "near zero", so low
 * values are dark and high values are bright. Using light->dark here would make
 * the quiet hours shout and the busy hours vanish.
 */
export const SEQ_LOW_TO_HIGH = ["#256abf", "#3987e5", "#86b6ef"] as const;

export const WIDTH = 1080;
export const HEIGHT = 1920;
export const FPS = 30;

/**
 * Mark specs are defined in the data-viz skill in CSS pixels, for a chart read at
 * arm's length in a browser. This video is 1080px wide but plays at roughly 390pt
 * on a phone, so a literal 24px bar would render as a hairline. SCALE converts the
 * spec's apparent thickness into this composition's pixels.
 */
export const SCALE = WIDTH / 390;

export const MARKS = {
  /** Spec caps bars at 24px; never fill the band, leave the remainder as air. */
  barMaxThickness: Math.round(24 * SCALE), // 66
  /** 4px rounded data-end, square at the baseline. */
  barRadius: Math.round(4 * SCALE), // 11
  /** 2px surface-coloured gap between adjacent bars -- the gap separates, not a stroke. */
  surfaceGap: Math.round(2 * SCALE), // 6
  gridHairline: Math.max(1, Math.round(1 * SCALE)), // 3
} as const;

export const FONT_STACK =
  '"SF Pro Display", -apple-system, "Helvetica Neue", "Segoe UI", Roboto, Arial, sans-serif';

/**
 * Auto-compact number formatting, per the stat-tile contract:
 * 1,284 / 12.9K / 4.2M / 1.2B.
 *
 * The billions branch is not optional here -- MLflow's all-time PyPI total is
 * past 1.2e9, and without it the number renders as the nonsense "1246.4M".
 */
export function compact(n: number): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "--";
  const abs = Math.abs(n);
  if (abs >= 1_000_000_000)
    return `${(n / 1_000_000_000).toFixed(1).replace(/\.0$/, "")}B`;
  if (abs >= 1_000_000) return `${(n / 1_000_000).toFixed(1).replace(/\.0$/, "")}M`;
  if (abs >= 10_000) return `${(n / 1_000).toFixed(1).replace(/\.0$/, "")}K`;
  return n.toLocaleString("en-US");
}

export function withCommas(n: number): string {
  return (n ?? 0).toLocaleString("en-US");
}

/**
 * Compact `shown`, but in the unit that `target` will end in.
 *
 * A counting number must not change unit mid-animation. Formatting each frame's
 * value on its own magnitude makes a count-up to 29,179 read
 * "6,229" -> "12.4K" -> "29.2K", and one to 1,246,383,032 walk through commas,
 * then K, then M, then B. Locking the unit to the destination gives a single
 * smooth ramp: "0.0K" -> "29.2K".
 */
export function compactLockedTo(shown: number, target: number): string {
  if (Number.isNaN(shown) || Number.isNaN(target)) return "--";
  const abs = Math.abs(target);
  if (abs >= 1_000_000_000) return `${(shown / 1_000_000_000).toFixed(1)}B`;
  if (abs >= 1_000_000) return `${(shown / 1_000_000).toFixed(1)}M`;
  if (abs >= 10_000) return `${(shown / 1_000).toFixed(1)}K`;
  return shown.toLocaleString("en-US");
}
