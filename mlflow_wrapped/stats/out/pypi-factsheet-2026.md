# MLflow on PyPI, 2026 -- fact sheet

Window: 2026-01-01 through 2026-12-10  
Generated: 2026-12-10T19:14:55+00:00  
Source: ClickHouse public PyPI dataset (mirror of BigQuery bigquery-public-data.pypi.file_downloads), queried as the public read-only `play` user

## Headline

| Stat | Value |
|---|---|
| `mlflow` downloads in 2026 | **362,474,814** |
| `mlflow` downloads 2025, same window | 229,749,282 |
| Year over year | **+57.8%** |
| `mlflow` all time (since 2018-05-25) | 1,246,383,032 |

## Do not sum these

Do NOT add these packages together. The released `mlflow` declares mlflow-skinny and mlflow-tracing as dependencies, so one `pip install mlflow` writes a download row for all three. Summing them triple-counts the same install.

| Package | 2026 | YoY | All time | Why it overlaps |
|---|---|---|---|---|
| `mlflow` | 362,474,814 | +57.8% | 1,246,383,032 | top-level; pulls in mlflow-skinny and mlflow-tracing |
| `mlflow-skinny` | 391,676,534 | +79.1% | 763,210,932 | also downloaded as a dependency of mlflow |
| `mlflow-tracing` | 197,463,025 | +615.5% | 231,154,371 | also downloaded as a dependency of mlflow (recent versions) |

## How people install it

Of `mlflow` downloads in 2026, **30.3%** of pip-or-uv installs came from uv.

| Installer | Downloads |
|---|---|
| pip | 246,985,472 |
| uv | 107,302,012 |
| poetry | 3,946,406 |
| unknown | 2,776,994 |
| Bazel | 528,231 |
| Nexus | 487,559 |
| requests | 313,399 |
| Browser | 91,101 |
| bandersnatch | 56,362 |
| devpi | 5,646 |

## Monthly, `mlflow`

| Month | Downloads |
|---|---|
| 2026-01 | 28,264,197 |
| 2026-02 | 31,673,841 |
| 2026-03 | 33,356,283 |
| 2026-04 | 35,755,126 |
| 2026-05 | 38,203,520 |
| 2026-06 | 39,255,847 |
| 2026-07 | 42,725,005 |
| 2026-08 | 39,677,942 |
| 2026-09 | 20,849,038 |
| 2026-10 | 21,323,437 |
| 2026-11 | 23,858,852 |
| 2026-12 | 7,531,726 |

## Trend warning

Largest month-over-month drop in per-day install rate: **45.7%**, at 2026-09.

Per-day install rate for `mlflow`, so a short final month does not register as a decline. A large drop here means the annual total is still up but the year did not end on momentum -- do not narrate this as accelerating growth. All of PyPI dipped in the same period, so the cause is at least partly ecosystem-wide.

## Cross-check

Over 2026-06-12 to 2026-12-09, the window both sources cover:

- ClickHouse: 180,424,325
- pypistats.org (without mirrors): 178,620,579
- Difference: 1.0% (within the 5% tolerance)

pypistats excludes mirror traffic while this dataset counts it; mirrors are a rounding error for MLflow, so a small gap is expected.

## Caveats

- A PyPI download is a file fetch, not a user. CI re-installs, Docker builds and mirrors all count; it measures reach, not people.
- Counts include mirror traffic. For MLflow that is a rounding error (bandersnatch is well under 0.1%).
- The headline figure is the `mlflow` package alone, which is what people normally mean by MLflow downloads.
