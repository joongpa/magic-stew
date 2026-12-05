import assert from "node:assert/strict";
import test from "node:test";
import { activeTimes, canRefreshModelDraft, canRetryEmptyDraft, manualPoseRoi, needsFirstPass, needsTrackedDraft, poseText, reviewTarget, retrySettings, samplingBucket, trainingCrop, type Clip, type Frame } from "../pose-labeler/labels";

test("10 fps sampling uses trim-relative buckets and excludes trim end", () => {
  const range = { start: 5.025, end: 5.425 };
  const timestamps = [5, 5.034, 5.067, 5.1, 5.125, 5.166, 5.224, 5.225, 5.4, 5.425];
  assert.deepEqual(timestamps.map(time => samplingBucket(time, range, 10)), [-1, 0, 0, 0, 1, 1, 1, 2, 3, -1]);
});

test("pending trim and sample rate changes deactivate the old frame plan", () => {
  const range = { start: 0, end: 1 };
  const times = [0, 0.1, 0.2];
  const clip: Clip = { id: "clip", name: "solve.mp4", duration: 2, range, fps: 10, plan: { range, fps: 10, times } };
  assert.deepEqual(activeTimes(clip), times);
  assert.deepEqual(activeTimes({ ...clip, range: { start: 0.1, end: 1 } }), []);
  assert.deepEqual(activeTimes({ ...clip, fps: 5 }), []);
});

test("export expands a square cube crop to include corrected support and preserves occlusion", () => {
  const sample: Frame = { clipId: "clip", time: 0.1, status: "reviewed", roi: [20, 10, 60, 50], annotations: [
    { classId: 6, x: 70, y: 40, box: [42, 31, 58, 48], visibility: 1, score: 0.96, presence: 0.999 },
  ] };
  const crop = trainingCrop(sample, 90, 60);
  assert.deepEqual(crop, [20, 5, 70, 55]);
  assert.equal(poseText(sample, crop), "6 0.72000000 0.69000000 0.56000000 0.34000000 1.00000000 0.70000000 1\n");

  const empty = { ...sample, roi: null, annotations: [] };
  assert.deepEqual(trainingCrop(empty, 90, 60), [0, -15, 90, 75]);
  assert.equal(poseText(empty, crop), "");
});

test("lower-score retries keep presence gates and respect manually edited drafts", () => {
  const settings = { thresholds: [0.25, 0.4, 0.25, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9], presenceThreshold: 0.05, bboxThreshold: 0.25, roiPadding: 0.4 };
  const relaxed = retrySettings(settings);
  assert.equal(relaxed.bboxThreshold, 0.1);
  assert.deepEqual(relaxed.thresholds, [0.15, 0.25, 0.15, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]);
  assert.equal(relaxed.presenceThreshold, settings.presenceThreshold);

  const draft: Frame = { clipId: "clip", time: 0.1, status: "draft", annotations: [], roi: null };
  assert.equal(needsFirstPass(draft), false);
  assert.equal(canRetryEmptyDraft(draft), true);
  assert.equal(canRetryEmptyDraft({ ...draft, edited: true }), false);
  assert.equal(canRetryEmptyDraft({ ...draft, lowerScores: true }), false);
  assert.equal(canRetryEmptyDraft({ ...draft, status: "reviewed" }), false);
});

test("sampled frames and restored blank drafts go through first pass before retry", () => {
  const pending: Frame = { clipId: "clip", time: 0.1, status: "draft", annotations: [] };
  for (const frame of [undefined, pending]) {
    assert.equal(needsFirstPass(frame), true);
    assert.equal(canRetryEmptyDraft(frame), false);
  }
  assert.equal(needsFirstPass({ ...pending, edited: true }), false);
  assert.equal(needsFirstPass({ ...pending, status: "reviewed" }), false);
  assert.equal(needsFirstPass({ ...pending, status: "skipped" }), false);
});

test("production-tracked first pass refreshes old automatic drafts and preserves corrections", () => {
  const draft: Frame = { clipId: "clip", time: 2, status: "draft", annotations: [], roi: [5, 5, 30, 30] };
  assert.equal(needsTrackedDraft(draft, 1), true);
  assert.equal(needsTrackedDraft({ ...draft, trackedFrom: 1 }, 1), false);
  assert.equal(needsTrackedDraft({ ...draft, trackedFrom: 0 }, 1), true);
  assert.equal(needsTrackedDraft({ ...draft, edited: true }, 1), false);
  assert.equal(needsTrackedDraft({ ...draft, excludedCubeBoxes: [[0, 0, 10, 10]] }, 1), false);
  assert.equal(needsTrackedDraft({ ...draft, lowerScores: true }, 1), false);
  assert.equal(needsTrackedDraft({ ...draft, status: "reviewed" }, 1), false);
  assert.equal(needsTrackedDraft({ ...draft, status: "skipped" }, 1), false);
});

test("rejecting a tracked draft masks the current ROI instead of the old acquisition box", () => {
  const draft: Frame = {
    clipId: "clip", time: 2, status: "draft", annotations: [],
    cube: { box: [5, 5, 20, 20], score: 0.8 }, roi: [15, 10, 40, 35],
  };
  assert.deepEqual(reviewTarget({ ...draft, roiSource: "detector" }), draft.cube?.box);
  assert.deepEqual(reviewTarget({ ...draft, roiSource: "tracker" }), draft.roi);
});

test("manual ROI uses a square inside the frame for reverse drags and edge selections", () => {
  assert.deepEqual(manualPoseRoi([40, 39, 10, 20], 100, 80), [10, 14, 40, 44]);
  assert.deepEqual(manualPoseRoi([95, 76, 98, 20], 100, 80), [44, 20, 100, 76]);
  assert.deepEqual(manualPoseRoi([0, 0, 100, 80], 100, 80), [10, 0, 90, 80]);
});

test("manual crops are review targets and are retained during automated passes", () => {
  const draft: Frame = { clipId: "clip", time: 2, status: "draft", annotations: [], roi: [10, 10, 30, 30], roiSource: "manual" };
  assert.deepEqual(reviewTarget(draft), draft.roi);
  assert.equal(needsTrackedDraft(draft, 1), false);
  assert.equal(canRetryEmptyDraft(draft), false);
});

test("rerunning first pass refreshes only untouched model drafts", () => {
  const draft: Frame = { clipId: "clip", time: 2, status: "draft", annotations: [], roi: null, trackedFrom: 1 };
  assert.equal(needsTrackedDraft(draft, 1), false);
  assert.equal(canRefreshModelDraft(draft), true);
  assert.equal(canRefreshModelDraft({ ...draft, roi: undefined }), false);
  assert.equal(canRefreshModelDraft({ ...draft, status: "reviewed" }), false);
  assert.equal(canRefreshModelDraft({ ...draft, status: "skipped" }), false);
  assert.equal(canRefreshModelDraft({ ...draft, roiSource: "manual" }), false);
  assert.equal(canRefreshModelDraft({ ...draft, edited: true }), false);
  assert.equal(canRefreshModelDraft({ ...draft, lowerScores: true }), false);
  assert.equal(canRefreshModelDraft({ ...draft, excludedCubeBoxes: [[0, 0, 10, 10]] }), false);
});
