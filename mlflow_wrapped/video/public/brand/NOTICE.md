# Third-party brand assets

## MLflow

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


## GitHub

`github-star-fill-24.svg` is `star-fill-24` from
[primer/octicons](https://github.com/primer/octicons), **MIT licensed**. Used on
the outro as the star glyph.

`src/components/GitHubStar.tsx` carries the same path data so the glyph can take a
fill from the palette, which an `<Img>` cannot do. The path was extracted from the
file above **by a script, not retyped** -- see the generator step in the commit that
added it.

The outro animates this vector rather than playing a GIF. A GIF is capped at 256
colours and bands visibly against this video's dark gradient, it softens when
scaled to 1080px, and it would be a third-party asset needing its own licence
check.

**One** star, not several -- `star 29.2K`, the same idiom GitHub itself uses beside
a repo's count. A row of five same-size stars reads as a 5-star *rating*, which is
a different claim from "29.2K people starred this". An interim version scattered
seven stars into a constellation to dodge that misread; a single star removes the
problem rather than working around it, and is what GitHub shows anyway.
