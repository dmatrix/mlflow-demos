import React from "react";
import { Series } from "remotion";
import { Backdrop } from "./components/Backdrop";
import type { Wrapped as WrappedData } from "./data";
import {
  AuthorsScene,
  ClockScene,
  FirstTimersScene,
  HeadlineScene,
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
 */
export const SCENES: {
  name: string;
  durationInFrames: number;
  component: React.FC<{ data: WrappedData }>;
}[] = [
  { name: "Title", durationInFrames: 240, component: TitleScene },
  { name: "Headline", durationInFrames: 420, component: HeadlineScene },
  { name: "Months", durationInFrames: 420, component: MonthsScene },
  { name: "People", durationInFrames: 420, component: PeopleScene },
  { name: "Releases", durationInFrames: 390, component: ReleasesScene },
  { name: "Lines", durationInFrames: 390, component: LinesScene },
  { name: "Reviewers", durationInFrames: 450, component: ReviewersScene },
  { name: "Authors", durationInFrames: 450, component: AuthorsScene },
  { name: "Clock", durationInFrames: 450, component: ClockScene },
  { name: "YouTube", durationInFrames: 450, component: YouTubeScene },
  { name: "Programmes", durationInFrames: 480, component: ProgrammesScene },
  { name: "FirstTimers", durationInFrames: 420, component: FirstTimersScene },
  { name: "Outro", durationInFrames: 270, component: OutroScene },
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
