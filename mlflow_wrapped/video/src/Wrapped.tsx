import React from "react";
import { Series } from "remotion";
import { Backdrop } from "./components/Backdrop";
import type { Wrapped as WrappedData } from "./data";
import {
  AuthorsScene,
  ClockScene,
  DownloadsScene,
  FirstTimersScene,
  HeadlineScene,
  InstallersScene,
  LinesScene,
  MonthsScene,
  OutroScene,
  PeopleScene,
  ProgrammesScene,
  ReleasesScene,
  ReviewersScene,
  TitleScene,
  YouTubeScene,
} from "./scenes";

/**
 * The running order. Durations are in frames at 30fps and sum to TOTAL_FRAMES,
 * which Root.tsx uses as the composition length -- so retiming a scene here is
 * the only edit needed, the composition follows.
 *
 * Timings are cut close to the point where each scene's animation finishes, to
 * keep the thing moving for a feed. The slowest inner animation is the 24-hour
 * histogram's staggered grow, which completes at frame 111; the shortest scene
 * holding such an animation is 210 frames. If you tighten these further, check
 * the stagger maths in the chart components first -- a scene that cuts before
 * its bars finish growing looks broken, not fast.
 */
export const SCENES: {
  name: string;
  durationInFrames: number;
  component: React.FC<{ data: WrappedData }>;
}[] = [
  { name: "Title", durationInFrames: 180, component: TitleScene },
  { name: "Headline", durationInFrames: 240, component: HeadlineScene },
  { name: "Months", durationInFrames: 270, component: MonthsScene },
  { name: "People", durationInFrames: 270, component: PeopleScene },
  { name: "Releases", durationInFrames: 210, component: ReleasesScene },
  { name: "Lines", durationInFrames: 210, component: LinesScene },
  { name: "Downloads", durationInFrames: 270, component: DownloadsScene },
  { name: "Installers", durationInFrames: 240, component: InstallersScene },
  { name: "Reviewers", durationInFrames: 300, component: ReviewersScene },
  { name: "Authors", durationInFrames: 300, component: AuthorsScene },
  { name: "Clock", durationInFrames: 300, component: ClockScene },
  { name: "YouTube", durationInFrames: 270, component: YouTubeScene },
  { name: "Programmes", durationInFrames: 330, component: ProgrammesScene },
  { name: "FirstTimers", durationInFrames: 270, component: FirstTimersScene },
  { name: "Outro", durationInFrames: 240, component: OutroScene },
];

export const TOTAL_FRAMES = SCENES.reduce(
  (sum, s) => sum + s.durationInFrames,
  0,
);

export const Wrapped: React.FC<{ data: WrappedData }> = ({ data }) => (
  <Backdrop>
    <Series>
      {SCENES.map(({ name, durationInFrames, component: C }) => (
        <Series.Sequence key={name} durationInFrames={durationInFrames}>
          <C data={data} />
        </Series.Sequence>
      ))}
    </Series>
  </Backdrop>
);
