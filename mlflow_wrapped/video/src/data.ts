/**
 * The video's data contract.
 *
 * The shape is produced by stats/build_wrapped.py, which merges the GitHub and
 * YouTube pulls. Nothing in the video fetches anything -- the payload is a static
 * file so that what renders is exactly what was reviewed in the fact sheet.
 */

import wrapped2026 from "../public/wrapped-2026.json";

export type Named = { login: string; count: number };
export type Ranked = { label: string; count: number };

export type Programme = {
  label: string;
  year: number;
  all_time: number;
};

export type Wrapped = {
  meta: {
    year: number;
    built_at: string;
    github_window: { from: string; through: string };
    sources: string[];
    verify_before_publishing: string;
  };
  code: {
    merged_prs: number;
    merged_prs_prior_year: number;
    yoy_growth_pct: number;
    authors: number;
    first_timers: number;
    releases: number;
    release_first: string | null;
    release_last: string | null;
    /** Releases outside the newest major line -- backports, e.g. v2.11.5. */
    release_backports: string[];
    lines_added: number;
    lines_removed: number;
    stars: number;
    forks: number;
  };
  rhythm: {
    prs_by_month: Record<string, number>;
    busiest_month: string | null;
    commits_by_local_hour: Record<string, number>;
    peak_local_hour: number;
    midnight_commits: number;
    small_hours_commits: number;
  };
  people: {
    top_reviewers: Named[];
    top_authors: Named[];
    first_timer_wall: string[];
    first_timer_total: number;
    new_maintainers: string[];
  };
  video: {
    subscribers: string | null;
    published: number;
    views: number;
    minutes: number;
    busiest_month: string | null;
    programmes: Programme[];
    top_video: { title?: string; views?: number; url?: string };
  };
  downloads: {
    package: string;
    this_year: number;
    prior_year: number;
    yoy_growth_pct: number;
    all_time: number;
    first_seen_year: string;
    by_month: Record<string, number>;
    uv_share_pct: number;
    installers: Ranked[];
    /** Flagged so no one writes a "momentum" line over a year that stepped down. */
    largest_monthly_drop_pct: number;
    largest_monthly_drop_month: string | null;
  };
};

export const DEFAULT_DATA = wrapped2026 as Wrapped;
