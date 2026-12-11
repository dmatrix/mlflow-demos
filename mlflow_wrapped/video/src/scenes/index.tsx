import React from "react";
import { interpolate, useCurrentFrame } from "remotion";
import { Scene } from "../components/Scene";
import { BigNumber } from "../components/BigNumber";
import { DeltaChip } from "../components/DeltaChip";
import { ColumnChart } from "../components/ColumnChart";
import { HourHistogram } from "../components/HourHistogram";
import { RankedRows } from "../components/RankedRows";
import { TwoSeriesRows } from "../components/TwoSeriesRows";
import { ScrollingNameWall } from "../components/ScrollingNameWall";
import { Logo, LogoMark } from "../components/Logo";
import { StarCount } from "../components/StarCount";
import { COLORS, compact, withCommas } from "../theme";
import type { Wrapped } from "../data";

type P = { data: Wrapped };

const MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const monthName = (key: string | null) =>
  key ? MONTH_NAMES[Number(key.slice(5)) - 1] ?? key : "";


/** 1. Title card -- the official lockup, and the year in the logo's two tones. */
export const TitleScene: React.FC<P> = ({ data }) => {
  const frame = useCurrentFrame();
  const scale = interpolate(frame, [0, 34], [0.88, 1], {
    extrapolateRight: "clamp",
    easing: (t) => 1 - Math.pow(1 - t, 3),
  });
  const markSpin = interpolate(frame, [0, 46], [-28, 0], {
    extrapolateRight: "clamp",
    easing: (t) => 1 - Math.pow(1 - t, 3),
  });
  const lockup = interpolate(frame, [10, 34], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const sub = interpolate(frame, [40, 64], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <div
      style={{
        position: "absolute",
        inset: 0,
        display: "flex",
        flexDirection: "column",
        justifyContent: "center",
        alignItems: "center",
        transform: `scale(${scale})`,
      }}
    >
      <div style={{ transform: `rotate(${markSpin}deg)` }}>
        <LogoMark size={210} />
      </div>
      <div style={{ marginTop: 46, opacity: lockup }}>
        <Logo width={470} />
      </div>
      <div style={{ fontSize: 142, fontWeight: 800, letterSpacing: -4, marginTop: 42 }}>
        Wrapped
      </div>
      {/* Gradient runs #0194E2 -> #43C9ED, the same two tones as the logo arcs.
          Decorative type, not a mark, which is the only place the cyan is allowed. */}
      <div
        style={{
          fontSize: 232,
          fontWeight: 800,
          letterSpacing: -8,
          lineHeight: 1,
          backgroundImage: `linear-gradient(100deg, ${COLORS.brand}, ${COLORS.brandLight})`,
          WebkitBackgroundClip: "text",
          backgroundClip: "text",
          color: "transparent",
        }}
      >
        {data.meta.year}
      </div>
      <div
        style={{
          fontSize: 38,
          color: COLORS.textSecondary,
          marginTop: 40,
          textAlign: "center",
          maxWidth: 820,
          lineHeight: 1.4,
          opacity: sub,
        }}
      >
        A year of the open-source project, its contributors and its community
      </div>
    </div>
  );
};

/**
 * 2. The headline number, with the year-over-year delta promoted.
 *
 * The growth figure used to live inside BigNumber's muted 36px sublabel, which
 * made the strongest number on the slide the least visible thing on it. It is now
 * its own badge, landing after the main count settles, with the prior-year
 * comparison left muted underneath so the eye goes to the delta rather than to
 * the arithmetic behind it.
 */
export const HeadlineScene: React.FC<P> = ({ data }) => (
  <Scene eyebrow="The headline" title="You shipped a lot.">
    <BigNumber value={data.code.merged_prs} label="pull requests merged" />
    <div style={{ height: 40 }} />
    {/* Wrapper so the chip hugs its content. As a direct child of the Scene's
        flex column it stretched full width and read as a progress bar. */}
    <div style={{ display: "flex" }}>
      <DeltaChip value={data.code.yoy_growth_pct} delay={58} />
    </div>
    <div style={{ fontSize: 36, color: COLORS.textSecondary, marginTop: 22 }}>
      on {data.meta.year - 1}&apos;s {withCommas(data.code.merged_prs_prior_year)}
    </div>
  </Scene>
);

/**
 * 3. Month-by-month rhythm.
 *
 * Carries a caption when the pull window ends mid-month. Without it the final
 * column reads as the quietest month of the year, when really it is a month that
 * has not finished -- a chart that misstates its own data.
 */
export const MonthsScene: React.FC<P> = ({ data }) => {
  const through = data.meta.github_window.through; // YYYY-MM-DD
  const months = Object.keys(data.rhythm.prs_by_month);
  const lastMonth = months[months.length - 1];
  const lastDayOfThatMonth = new Date(
    Number(through.slice(0, 4)),
    Number(through.slice(5, 7)),
    0,
  ).getDate();
  const isPartial =
    lastMonth === through.slice(0, 7) &&
    Number(through.slice(8, 10)) < lastDayOfThatMonth;

  return (
    <Scene
      eyebrow="Month by month"
      title={`${monthName(data.rhythm.busiest_month)} was the busiest`}
    >
      <ColumnChart
        data={data.rhythm.prs_by_month}
        highlightKey={data.rhythm.busiest_month}
        formatLabel={monthName}
      />
      {isPartial ? (
        <div style={{ marginTop: 26, fontSize: 28, color: COLORS.textMuted }}>
          {monthName(lastMonth)} is partial — through {through}
        </div>
      ) : null}
    </Scene>
  );
};

/** 4. Who showed up. */
export const PeopleScene: React.FC<P> = ({ data }) => (
  <Scene eyebrow="Who showed up" title="Behind those PRs">
    <BigNumber value={data.code.authors} label="people landed a PR" size={200} />
    <div style={{ height: 76 }} />
    <BigNumber
      value={data.code.first_timers}
      label="were doing it for the first time"
      sublabel="the review queue is glad to have you"
      size={200}
      delay={30}
    />
  </Scene>
);

/** 5. Releases. */
export const ReleasesScene: React.FC<P> = ({ data }) => (
  <Scene eyebrow="Shipped" title="Stable releases">
    <BigNumber value={data.code.releases} label="releases cut this year" size={230} />
    <div
      style={{
        marginTop: 56,
        fontSize: 44,
        color: COLORS.textSecondary,
        fontWeight: 600,
      }}
    >
      {data.code.release_first}
      <span style={{ color: COLORS.textMuted }}>  to  </span>
      {data.code.release_last}
    </div>
  </Scene>
);

/** 6. Code volume -- including the part that got deleted. */
export const LinesScene: React.FC<P> = ({ data }) => {
  const frame = useCurrentFrame();
  const o = interpolate(frame, [40, 70], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return (
    <Scene eyebrow="Lines of code" title="Written, and taken back out">
      <div style={{ fontSize: 200, fontWeight: 800, color: COLORS.brand, letterSpacing: -6 }}>
        +{compact(data.code.lines_added)}
      </div>
      <div style={{ fontSize: 44, color: COLORS.textSecondary, marginTop: 8 }}>
        lines added
      </div>
      <div style={{ height: 70 }} />
      <div
        style={{
          fontSize: 200,
          fontWeight: 800,
          color: COLORS.amber,
          letterSpacing: -6,
          opacity: o,
        }}
      >
        -{compact(data.code.lines_removed)}
      </div>
      <div style={{ fontSize: 44, color: COLORS.textSecondary, marginTop: 8, opacity: o }}>
        lines removed
      </div>
    </Scene>
  );
};

/** 9. When the work actually happened. */
export const ClockScene: React.FC<P> = ({ data }) => (
  <Scene
    eyebrow="Round the clock"
    title="Commits by hour, in each author's own timezone"
  >
    <HourHistogram hours={data.rhythm.commits_by_local_hour} />
    <div style={{ marginTop: 48, fontSize: 44, lineHeight: 1.4 }}>
      <span style={{ color: COLORS.brand, fontWeight: 800 }}>
        {withCommas(data.rhythm.midnight_commits)}
      </span>
      <span style={{ color: COLORS.textSecondary }}> commits landed in the midnight hour.</span>
      <br />
      <span style={{ color: COLORS.textSecondary }}>Another </span>
      <span style={{ color: COLORS.brand, fontWeight: 800 }}>
        {withCommas(data.rhythm.small_hours_commits - data.rhythm.midnight_commits)}
      </span>
      <span style={{ color: COLORS.textSecondary }}> before 5am.</span>
    </div>
  </Scene>
);

/** 10. The channel. */
export const YouTubeScene: React.FC<P> = ({ data }) => (
  <Scene eyebrow="On screen" title="MLflow on YouTube">
    <BigNumber value={data.video.published} label="videos published" size={200} />
    <div style={{ height: 64 }} />
    <BigNumber
      value={data.video.views}
      label="views on them"
      sublabel={`${withCommas(data.video.minutes)} minutes of MLflow, published this year`}
      size={200}
      delay={30}
    />
  </Scene>
);

/** 11. Community programmes -- meetups, ambassadors, webinars. */
export const ProgrammesScene: React.FC<P> = ({ data }) => (
  <Scene eyebrow="The community" title="Where the videos came from">
    <TwoSeriesRows
      rows={data.video.programmes}
      yearLabel={String(data.meta.year)}
    />
  </Scene>
);

/**
 * 12. First-time contributors -- all of them, by name.
 *
 * Scrolls rather than truncating, so no one is reduced to a "+ N more" count.
 */
export const FirstTimersScene: React.FC<P> = ({ data }) => {
  const frame = useCurrentFrame();
  const thanks = interpolate(frame, [26, 56], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return (
    <Scene
      eyebrow="Welcome"
      title={`${withCommas(data.people.first_timer_total)} first-time contributors`}
    >
      <div style={{ fontSize: 36, color: COLORS.textPrimary, lineHeight: 1.4,
                    marginTop: -22, marginBottom: 34, opacity: thanks }}>
        We want to thank all these first-time contributors for their valuable
        contributions and efforts!
      </div>
      <ScrollingNameWall names={data.people.first_timer_wall} />
    </Scene>
  );
};

/**
 * 14. Downloads.
 *
 * Shows the `mlflow` package alone, on purpose. The other two first-party
 * distributions (mlflow-skinny, mlflow-tracing) are dependencies of `mlflow`, so
 * putting all three on screen invites a viewer to add them up and triple-count a
 * single install. See stats/mlflow_pypi_stats.py.
 */
export const DownloadsScene: React.FC<P> = ({ data }) => {
  const d = data.downloads;
  return (
    <Scene eyebrow="Reach" title="Downloads from PyPI">
      <BigNumber
        value={d.this_year}
        label={`downloads of ${d.package}`}
        size={168}
      />
      <div style={{ height: 30 }} />
      {/* Chip at 72px, against the headline scene's 92px. Same treatment, lower
          in the hierarchy -- the headline is the hero number, this is a second
          beat, and matching sizes would flatten that. */}
      <div style={{ display: "flex" }}>
        <DeltaChip value={d.yoy_growth_pct} delay={54} fontSize={72} />
      </div>
      <div style={{ fontSize: 34, color: COLORS.textSecondary, marginTop: 18 }}>
        on {data.meta.year - 1}
      </div>
      <div style={{ height: 52 }} />
      {/* Delayed to 96 so the cascade is: count, delta, all-time. At the old 34
          the all-time figure was counting while the delta was still arriving. */}
      <BigNumber
        value={d.all_time}
        label={`all time, since ${d.first_seen_year}`}
        size={180}
        delay={96}
        compactValue
      />
    </Scene>
  );
};

/** 15. How people install it -- the uv story. */
export const InstallersScene: React.FC<P> = ({ data }) => {
  const d = data.downloads;
  return (
    <Scene eyebrow="How you install it" title={`uv is ${d.uv_share_pct}% of installs`}>
      <RankedRows rows={d.installers} />
      <div style={{ marginTop: 44, fontSize: 30, color: COLORS.textMuted }}>
        {d.package} downloads by installer, {data.meta.year}. The {d.uv_share_pct}%
        above is uv's share of pip-and-uv installs only.
      </div>
    </Scene>
  );
};

/** 13. Outro -- the star burst, the count, and the sign-off. */
export const OutroScene: React.FC<P> = ({ data }) => {
  const frame = useCurrentFrame();
  const thanks = interpolate(frame, [96, 126], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const signoff = interpolate(frame, [132, 162], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return (
    <div
      style={{
        position: "absolute",
        inset: 0,
        display: "flex",
        flexDirection: "column",
        justifyContent: "center",
        alignItems: "center",
        padding: "0 86px",
        textAlign: "center",
      }}
    >
      <Logo width={360} />
      <div style={{ height: 86 }} />
      <StarCount
        value={data.code.stars}
        label="stars on github.com/mlflow/mlflow"
        delay={14}
      />
      <div
        style={{
          fontSize: 54,
          fontWeight: 700,
          marginTop: 72,
          opacity: thanks,
          lineHeight: 1.3,
        }}
      >
        Thank you to everyone who
        <br />
        wrote, reviewed, tested,
        <br />
        spoke and asked questions.
      </div>
      <div
        style={{
          fontSize: 48,
          color: COLORS.brand,
          marginTop: 56,
          opacity: signoff,
          fontWeight: 700,
        }}
      >
        See you in {data.meta.year + 1}.
      </div>
    </div>
  );
};
