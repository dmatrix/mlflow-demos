import { Config } from "@remotion/cli/config";

// 9:16 for the LinkedIn / Shorts feed. Scale lives on the composition, not here.
Config.setVideoImageFormat("jpeg");
Config.setOverwriteOutput(true);
// CRF 18 keeps large flat areas of the dark background free of banding, which
// shows up badly on big type. The default 28 bands visibly on this palette.
Config.setCrf(18);
