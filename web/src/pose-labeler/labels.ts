import { squareRoi, type Box, type CubeBox, type FrameResult, type Settings } from "../lib/detector";
import type { SolveRange } from "../lib/solve-range";

export interface Clip {
  id: string;
  name: string;
  duration: number;
  range: SolveRange;
  fps: number;
  plan: { range: SolveRange; fps: number; times: number[] } | null;
}

export interface Annotation {
  classId: number;
  x: number;
  y: number;
  box: Box;
  visibility: 1 | 2;
  score?: number;
  presence?: number;
}

export interface Frame {
  clipId: string;
  time: number;
  status: "draft" | "reviewed" | "skipped";
  annotations: Annotation[];
  roi?: Box | null;
  roiSource?: FrameResult["roiSource"];
  trackedFrom?: number;
  cube?: CubeBox | null;
  excludedCubeBoxes?: Box[];
  lowerScores?: boolean;
  edited?: boolean;
}

export function retrySettings(settings: Settings): Settings {
  const retryScores = [0.15, 0.25, 0.15, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60];
  return {
    ...settings,
    bboxThreshold: Math.min(settings.bboxThreshold, 0.10),
    thresholds: settings.thresholds.map((threshold, i) => Math.min(threshold, retryScores[i] ?? threshold)),
  };
}

export function needsFirstPass(frame: Frame | undefined): boolean {
  return !frame || (frame.status === "draft" && frame.roi === undefined && !frame.annotations.length && !frame.edited);
}

export function canRefreshModelDraft(frame: Frame | undefined): boolean {
  return !!frame && frame.status === "draft" && frame.roi !== undefined && frame.roiSource !== "manual" &&
    !frame.edited && !frame.lowerScores && !frame.excludedCubeBoxes?.length;
}

export function needsTrackedDraft(frame: Frame | undefined, trimStart: number): boolean {
  return needsFirstPass(frame) || (frame?.trackedFrom !== trimStart && canRefreshModelDraft(frame));
}

export function reviewTarget(frame: Frame): Box | undefined {
  return frame.roiSource === "tracker" || frame.roiSource === "manual" ? frame.roi ?? undefined : frame.cube?.box;
}

export function canRetryEmptyDraft(frame: Frame | undefined): boolean {
  return !!frame && frame.status === "draft" && frame.roi !== undefined && frame.roiSource !== "manual" &&
    !frame.annotations.length && !frame.edited && !frame.lowerScores;
}

export const frameKey = (clipId: string, time: number) => `${clipId}/${time}`;
export const limit = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));

export function activeTimes(clip: Clip): number[] {
  const { range, fps, plan } = clip;
  return plan && plan.fps === fps && plan.range.start === range.start && plan.range.end === range.end ? plan.times : [];
}

export function samplingBucket(time: number, range: SolveRange, fps: number): number {
  if (time < range.start || time >= range.end) return -1;
  return Math.floor((time - range.start) * fps + 1e-9);
}

export function constrainBox(box: Box, width: number, height: number): Box {
  const left = limit(Math.min(box[0], box[2]), 0, width - 1);
  const top = limit(Math.min(box[1], box[3]), 0, height - 1);
  return [left, top, limit(Math.max(box[0], box[2]), left + 1, width), limit(Math.max(box[1], box[3]), top + 1, height)];
}

export function manualPoseRoi([x0, y0, x1, y1]: Box, width: number, height: number): Box {
  const side = Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)));
  return squareRoi((x0 + x1) / 2, (y0 + y1) / 2, side, width, height);
}

export function draftFrame(clipId: string, time: number, result: FrameResult, width: number, height: number,
  excludedCubeBoxes: Box[] = [], lowerScores = false,
): Frame {
  return {
    clipId, time, status: "draft", roi: result.roi, roiSource: result.roiSource, cube: result.cube, excludedCubeBoxes, lowerScores,
    annotations: result.detections
      .filter(point => point.x >= 0 && point.x <= width && point.y >= 0 && point.y <= height)
      .map(point => ({
        classId: point.classId, x: point.x, y: point.y,
        box: constrainBox(point.box, width, height),
        visibility: 2, score: point.score, presence: point.presence,
      })),
  };
}

function support(annotation: Annotation): Box {
  const { x, y, box } = annotation;
  return [Math.min(x, box[0]), Math.min(y, box[1]), Math.max(x, box[2]), Math.max(y, box[3])];
}

/** Use the detector's ROI where possible and expand it to fit corrected annotations. */
export function trainingCrop(frame: Frame, width: number, height: number): Box {
  const boxes = frame.annotations.map(support);
  if (frame.roi) boxes.push(frame.roi);
  if (!boxes.length) boxes.push([0, 0, width, height]);
  const left = Math.floor(Math.min(...boxes.map(box => box[0])));
  const top = Math.floor(Math.min(...boxes.map(box => box[1])));
  const right = Math.ceil(Math.max(...boxes.map(box => box[2])));
  const bottom = Math.ceil(Math.max(...boxes.map(box => box[3])));
  const span = Math.max(right - left, bottom - top);
  const side = !frame.roi && frame.annotations.length ? Math.ceil(span * 1.4) : span;
  const x = limit(Math.floor((left + right - side) / 2), Math.min(0, width - side), Math.max(0, width - side));
  const y = limit(Math.floor((top + bottom - side) / 2), Math.min(0, height - side), Math.max(0, height - side));
  return [x, y, x + side, y + side];
}

export function poseText(frame: Frame, [left, top, right, bottom]: Box): string {
  const lines = frame.annotations.map(annotation => {
    const [x0, y0, x1, y1] = support(annotation);
    const width = right - left, height = bottom - top;
    const values = [
      ((x0 + x1) / 2 - left) / width, ((y0 + y1) / 2 - top) / height,
      (x1 - x0) / width, (y1 - y0) / height,
      (annotation.x - left) / width, (annotation.y - top) / height,
    ];
    return [annotation.classId, ...values.map(value => value.toFixed(8)), annotation.visibility].join(" ");
  });
  return lines.length ? lines.join("\n") + "\n" : "";
}
