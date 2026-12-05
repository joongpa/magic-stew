import assert from "node:assert/strict";
import test from "node:test";
import { trimPreviewFrameAt, trimPreviewTimes } from "./trim-preview";

test("preview sampling covers the track with a bounded number of increasing timestamps", () => {
  const clip = trimPreviewTimes(2, 4);
  assert.equal(clip.length, 60);
  assert.equal(clip[0], 2);
  assert.ok(clip.at(-1)! < 4 && clip.at(-1)! > 3.99);
  const long = trimPreviewTimes(0, 900);
  assert.equal(long.length, 1_800);
  assert.ok(long.every((time, i) => i === 0 || time > long[i - 1]));
  assert.ok(long.at(-1)! > 899.99);
  assert.deepEqual(trimPreviewTimes(1, 1), []);
});

test("scrubbing uses nearest cached source timestamps, including irregular gaps", () => {
  const frames = [0.15, 0.51, 1.75].map(timestamp => ({ timestamp, image: new Blob() }));
  assert.equal(trimPreviewFrameAt(frames, 0)?.timestamp, 0.15);
  assert.equal(trimPreviewFrameAt(frames, 0.6)?.timestamp, 0.51);
  assert.equal(trimPreviewFrameAt(frames, 1.4)?.timestamp, 1.75);
  assert.equal(trimPreviewFrameAt(frames, 3)?.timestamp, 1.75);
  assert.equal(trimPreviewFrameAt([], 1), undefined);
});
