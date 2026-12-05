import { reviewIndex } from "./frame-review";

const PREVIEW_FPS = 30;
const MAX_PREVIEW_FRAMES = 1_800;

export interface TrimPreviewFrame {
  timestamp: number;
  image: Blob;
}

export type TrimPreviewMessage =
  | { type: "progress"; fraction: number }
  | { type: "ready"; frames: TrimPreviewFrame[] }
  | { type: "error" };

export function trimPreviewTimes(start: number, end: number): number[] {
  const duration = end - start;
  if (!Number.isFinite(duration) || duration <= 0) return [];
  const count = Math.min(MAX_PREVIEW_FRAMES, Math.ceil(duration * PREVIEW_FPS));
  // The track end is exclusive. Sample near that boundary for the end handle.
  const last = Math.max(start, end - 0.000001);
  return Array.from({ length: count }, (_, i) => start + (last - start) * i / Math.max(1, count - 1));
}

export function trimPreviewFrameAt(frames: readonly TrimPreviewFrame[], timestamp: number): TrimPreviewFrame | undefined {
  return frames[reviewIndex(frames, timestamp)];
}
