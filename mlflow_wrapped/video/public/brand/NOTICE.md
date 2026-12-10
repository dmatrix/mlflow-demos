# MLflow brand assets

Copied verbatim from [`mlflow/mlflow/assets`](https://github.com/mlflow/mlflow/tree/master/assets)
at the revision current on 2026-12-10. MLflow is licensed Apache-2.0.

| File | Use |
|---|---|
| `logo-white.svg` | Full lockup, white wordmark + two-tone mark. **The one to use on this video's dark surface.** |
| `logo.svg` | Same lockup with a `#333333` wordmark, for light backgrounds. Unused here, kept for reference. |
| `icon.svg` | The mark alone, no wordmark. |

These are copied rather than transcribed into JSX on purpose: retyping path data
is a silent way to end up shipping a subtly wrong logo.

Official colours, counted from the artwork:

| Hex | Role in the artwork |
|---|---|
| `#0194E2` | Primary blue. 6 of the 9 paths. |
| `#43C9ED` | Cyan highlight. 1 path. |
| `#333333` | Wordmark on light backgrounds. |

`#43C9ED` is **decorative only** in this video and never encodes data -- it sits at
OKLCH L 0.779, outside the 0.48-0.67 band a mark needs on a dark surface, so as a
data colour it would outshout every real value on screen. See `src/theme.ts`.
