import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  decode,
  decodePose,
  decodeCube,
  letterbox,
  rgbaToChw,
  RoiTracker,
  roiTransform,
} from "./detector";
import { groupStickerProposals, searchColorWeights, withStickerPoints } from "./sticker-groups";
import { poseObservations } from "./pose-fitter";
import type { FrameResult, ModelManifest, Settings } from "./detector";

const manifest = JSON.parse(
  readFileSync(
    new URL("../../public/models/detector.json", import.meta.url),
    "utf8",
  ),
) as ModelManifest;
const settings: Settings = {
  thresholds: manifest.classThresholds,
  presenceThreshold: 0.05,
  bboxThreshold: 0.25,
  roiPadding: 0.4,
};
const t = letterbox(160, 160, 160, false);
function tensor(rows: number[][]): Float32Array {
  return new Float32Array(
    Array.from({ length: 16 }, (_, channel) =>
      rows.map((row) => row[channel]),
    ).flat(),
  );
}
function row(
  classId: number,
  score: number,
  presence = 0.99,
  x = 80,
  y = 80,
): number[] {
  const r = [x, y, 10, 10, ...Array(9).fill(0.01), x, y, presence];
  r[4 + classId] = score;
  return r;
}

test("RGB normalization is planar NCHW and ignores alpha", () => {
  assert.deepEqual(
    [...rgbaToChw(new Uint8ClampedArray([255, 0, 128, 0, 0, 255, 0, 255]))],
    [1, 0, 0, 1, Math.fround(128 / 255), 0],
  );
});

test("letterbox uses integer padding and restores source coordinates", () => {
  const transform = letterbox(640, 360, 160, false);
  assert.equal(transform.padY, 35);
  const [d] = decode(
    tensor([row(0, 0.8, 0.99, 80, 80)]),
    [1, 16, 1],
    transform,
    manifest,
    settings,
  );
  assert.equal(d.x, 320);
  assert.equal(d.y, 180);
  const crop = letterbox(640, 360, 160, true);
  assert.equal(crop.cropX, 140);
  assert.equal(crop.padY, 0);
  const [cropped] = decode(
    tensor([row(0, 0.8, 0.99, 0, 0)]),
    [1, 16, 1],
    crop,
    manifest,
    settings,
  );
  assert.equal(cropped.x, 140);
  assert.equal(cropped.y, 0);
});

test("object scores determine per-class filtering, separately from presence", () => {
  const data = tensor([
    row(3, 0.89, 1),
    row(3, 0.95, 0.2),
    row(0, 0.3, 0.06),
    row(1, 0.39, 1),
    row(2, 0.8, 0.01),
  ]);
  const detections = decode(data, [1, 16, 5], t, manifest, settings);
  assert.equal(detections.length, 1);
  assert.equal(detections[0].classId, 0);
  assert.ok(detections[0].score < 0.31 && detections[0].presence < 0.07);
});

test("class-aware NMS suppresses duplicates but retains coincident different classes", () => {
  assert.deepEqual(
    decode(
      tensor([row(0, 0.8), row(0, 0.6), row(1, 0.9)]),
      [1, 16, 3],
      t,
      manifest,
      settings,
    ).map((d) => d.classId),
    [1, 0],
  );
});

test("pose inspection keeps landmark and pre-NMS sticker class scores without changing baseline detections", () => {
  const white = row(3, 0.98);
  white[4 + 4] = 0.3;
  const corner = row(0, 0.4);
  corner[5] = 0.31;
  const data = tensor([
    white, row(3, 0.96), row(4, 0.94, 0.98, 81),
    row(4, 0.89), row(3, 0.95, 0.24),
    row(7, 0.97, 0.98, 87), corner,
  ]);
  const dims = [1, 16, 7];
  const baseline = decode(data, dims, t, manifest, settings);
  const inspected = decodePose(data, dims, t, manifest, settings, true);
  assert.deepEqual(inspected.detections.map(d => [d.classId, d.score, d.x, d.y]),
    baseline.map(d => [d.classId, d.score, d.x, d.y]));
  assert.deepEqual(inspected.detections.find(d => d.classId === 0)?.landmarkScores,
    [0.4, 0.31, 0.01].map(Math.fround));
  assert.equal(baseline.find(d => d.classId === 0)?.landmarkScores, undefined);
  const proposals = inspected.stickerProposals!;
  assert.deepEqual(proposals.map(p => p.classId), [3, 7, 3, 4]);
  assert.equal(proposals[0].colorScores[1], Math.fround(0.3));
  const groups = groupStickerProposals(proposals, inspected.stickerEvidence!);
  assert.deepEqual(groups.map(g => [g.classId, g.x, g.proposalCount]), [[3, 80, 4], [7, 87, 1]]);
  assert.equal(groups[0].colorScores[1], Math.fround(0.94));
  assert.ok(groups[0].colorWeights[1] > 0.45);
});

test("sub-gate color evidence changes weights without admitting a new sticker", () => {
  const data = tensor([
    row(3, 0.98),
    row(4, 0.86, 0.98, 81),
    row(5, 0.20, 0.98, 79),
    row(6, 0.89, 0.98, 120),
    row(7, 0.80, 0.24),
  ]);
  const { stickerProposals, stickerEvidence } = decodePose(data, [1, 16, 5], t, manifest, settings, true);
  assert.deepEqual(stickerProposals!.map(p => p.classId), [3]);
  const groups = groupStickerProposals(stickerProposals!, stickerEvidence!);
  assert.equal(groups.length, 1);
  const [sticker] = groups;
  assert.equal(sticker.classId, 3);
  assert.equal(sticker.score, Math.fround(0.98));
  assert.equal(sticker.belowGateCount, 2);
  assert.equal(sticker.colorScores[1], Math.fround(0.86));
  assert.equal(sticker.colorScores[2], Math.fround(0.20));
  assert.ok(sticker.colorWeights[1] > 0.4);
  assert.equal(sticker.colorScores[3], Math.fround(0.01));
  assert.equal(sticker.colorScores[4], Math.fround(0.01));
});

test("pose fitting and search use one lab sticker per group with weights in the same order", () => {
  const data = tensor([
    row(3, 0.98), row(4, 0.92, 0.98, 81), row(5, 0.08, 0.98, 79),
    row(5, 0.86, 0.98, 120), row(6, 0.94, 0.98, 60), row(0, 0.95),
  ]);
  const dims = [1, 16, 6];
  const production = decodePose(data, dims, t, manifest, settings, false, true);
  const groups = groupStickerProposals(production.stickerProposals!, production.stickerEvidence!);
  assert.deepEqual(production.detections.map(point => point.classId), [3, 0, 6, 4]);
  const detections = withStickerPoints(production.detections, groups);
  assert.deepEqual(detections.map(point => point.classId), [3, 6, 0]);
  assert.equal(detections[2].landmarkScores, undefined);
  assert.deepEqual(poseObservations({ detections, transform: t } as FrameResult).observations.stickers,
    [[80, 80], [60, 80]]);
  const weights = searchColorWeights(detections)!;
  assert.deepEqual(weights, groups.map(group => group.colorWeights));
  assert.ok(weights[0]![1] > 0.4);
  assert.ok(weights[0]![2] > 0.03);
  assert.equal(searchColorWeights(decode(data, dims, t, manifest, settings)), undefined);
});

test("NMS precedes presence filtering, matching the native prediction order", () => {
  assert.equal(
    decode(
      tensor([row(0, 0.9, 0.01), row(0, 0.8, 1)]),
      [1, 16, 2],
      t,
      manifest,
      settings,
    ).length,
    0,
  );
});

test("rejects incompatible tensor layouts and clips keypoints like the native predictor", () => {
  assert.throws(
    () => decode(new Float32Array(9), [1, 9], t, manifest, settings),
    /Unexpected/,
  );
  assert.equal(
    decode(
      tensor([row(0, 0.9, 0.99, 80, 10)]),
      [1, 16, 1],
      letterbox(640, 360, 160, false),
      manifest,
      settings,
    )[0].y,
    0,
  );
});

test("cube acquisition uses its own score, the best cube, and full-frame letterbox mapping", () => {
  // [1,5,3]: cx, cy, width, height, cube score (there is no keypoint channel).
  const data = new Float32Array([
    80, 100, 120, 80, 80, 80, 20, 20, 20, 20, 20, 20, 0.1, 0.8, 0.7,
  ]);
  const cube = decodeCube(
    data,
    [1, 5, 3],
    letterbox(640, 360, 160, false),
    0.25,
  );
  assert.deepEqual(cube?.box, [360, 140, 440, 220]);
  assert.ok(cube && Math.abs(cube.score - 0.8) < 1e-6);
  assert.equal(decodeCube(data, [1, 5, 3], t, 0.9), null);
  assert.throws(() => decodeCube(data, [1, 6, 3], t, 0.25), /Unexpected cube/);
});

test("a pose inside an offset ROI maps into the original full frame", () => {
  const transform = roiTransform(1280, 720, 160, [100, 120, 300, 320]);
  const [point] = decode(
    tensor([row(0, 0.8, 0.99, 80, 80)]),
    [1, 16, 1],
    transform,
    manifest,
    settings,
  );
  assert.equal(point.x, 200);
  assert.equal(point.y, 220);
});

function point(x: number, y: number) {
  return {
    classId: 0,
    score: 0.9,
    presence: 0.9,
    x,
    y,
    box: [x - 1, y - 1, x + 1, y + 1] as [number, number, number, number],
  };
}

test("ROI tracker matches the native acquisition, movement, miss and reacquisition example", () => {
  const tracker = new RoiTracker();
  const cube = {
    box: [10, 10, 30, 30] as [number, number, number, number],
    score: 0.9,
  };
  assert.deepEqual(tracker.initialize(cube, 60, 60, 0), [10, 10, 30, 30]);
  tracker.observe([point(20, 15), point(29.9, 25)], 60, 60, 1, 0);
  assert.deepEqual(tracker.roi, [15, 10, 35, 30]);
  assert.equal(tracker.cube, cube); // acquisition score remains the last actual bbox score
  tracker.observe([], 60, 60, 1, 0);
  assert.equal(tracker.roi, null);
  assert.equal(tracker.cube, null);
  assert.deepEqual(tracker.initialize(cube, 60, 60, 0), [10, 10, 30, 30]);
});

test("ROI padding, base-side floor and clipping match the native renderer", () => {
  const tracker = new RoiTracker();
  assert.deepEqual(
    tracker.initialize({ box: [10, 10, 30, 30], score: 0.9 }, 100, 100, 0.8),
    [0, 0, 52, 52],
  );
  tracker.observe([point(26, 26)], 100, 100, 1.4, 0.18);
  assert.deepEqual(tracker.roi, [0, 0, 52, 52]);
  tracker.reset();
  assert.deepEqual(
    tracker.initialize({ box: [20, 20, 50, 50], score: 0.9 }, 100, 100, 0.8),
    [0, 0, 78, 78],
  );
});

test("global prefilter and max-det precede per-class pose thresholds", () => {
  const rows = Array.from({ length: 129 }, (_, i) =>
    row(
      3,
      0.8 - i * 0.0001,
      0.99,
      (i % 16) * 12 + 5,
      Math.floor(i / 16) * 12 + 5,
    ),
  );
  rows.push(row(0, 0.3, 0.99, 155, 155));
  // The native 128 slots are occupied by sticker objects that later fail 0.90.
  assert.equal(
    decode(tensor(rows), [1, 16, rows.length], t, manifest, settings).length,
    0,
  );
});

test("cube acquisition skips rejected boxes and overlapping alternatives", () => {
  const transform = letterbox(640, 640, 640, false);
  const outputs = new Float32Array([
    110, 155, 440,
    110, 110, 420,
    100, 100, 80,
    100, 100, 80,
    0.95, 0.9, 0.8,
  ]);
  const shape = [1, 5, 3];
  const initial = decodeCube(outputs, shape, transform, 0.25);
  assert.deepEqual(initial?.box, [60, 60, 160, 160]);
  const replacement = decodeCube(outputs, shape, transform, 0.25, [initial!.box]);
  assert.deepEqual(replacement?.box, [400, 380, 480, 460]);
  assert.equal(decodeCube(outputs, shape, transform, 0.25, [initial!.box, replacement!.box]), null);
});

test("an extra frame can update an isolated ROI without resetting the active tracker", () => {
  const tracker = new RoiTracker();
  const acquired = tracker.initialize({ box: [25, 25, 65, 65], score: 0.9 }, 100, 100, 0.25);
  const isolated = tracker.copy();
  isolated.observe([], 100, 100, 1.4, 0.18);
  assert.equal(isolated.roi, null);
  assert.deepEqual(tracker.roi, acquired);
  assert.equal(tracker.cube?.score, 0.9);
});
