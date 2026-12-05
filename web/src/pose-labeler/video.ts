import { ALL_FORMATS, BlobSource, CanvasSink, Input, VideoSampleSink } from "mediabunny";
import { FramePrefetcher, videoFrameSelector } from "../lib/frame-stream";
import { samplingBucket, type Clip } from "./labels";

export async function openClip(file: File) {
  const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
  try {
    const track = await input.getPrimaryVideoTrack();
    if (!track || !(await track.canDecode())) throw new Error("Cannot decode this video. Try an H.264 MP4.");
    const duration = await track.computeDuration();
    if (!Number.isFinite(duration) || duration <= 0) throw new Error("This video has no usable duration.");
    return {
      duration,
      sink: new CanvasSink(track, { poolSize: 2 }),
      samples: new VideoSampleSink(track),
      async selector(start: number) {
        return videoFrameSelector(await track.computeFrameRateMetrics(), start);
      },
      close: () => input.dispose(),
    };
  } catch (error) {
    input.dispose();
    throw error;
  }
}

export async function sampleClip(sink: VideoSampleSink, clip: Clip, stopped: () => boolean) {
  const times: number[] = [];
  let previous = -1;
  for await (const sample of sink.samples(clip.range.start, clip.range.end)) {
    const { timestamp } = sample;
    sample.close();
    if (stopped()) return null;
    const bucket = samplingBucket(timestamp, clip.range, clip.fps);
    if (bucket > previous) {
      times.push(timestamp);
      previous = bucket;
    }
  }
  return times;
}

/** Replay production frames from the trim boundary and additionally yield requested review timestamps. */
async function* trackingSamples(
  source: Awaited<ReturnType<typeof openClip>>, clip: Clip, requested: number[], stopped: () => boolean,
) {
  const selector = await source.selector(clip.range.start);
  let next = 0;
  for await (const sample of source.sink.canvases(clip.range.start, clip.range.end)) {
    if (stopped() || next >= requested.length) return;
    const time = requested[next];
    if (sample.timestamp - time > 0.000001) break;
    const review = Math.abs(sample.timestamp - time) <= 0.000001;
    const advance = selector.accept(sample.timestamp);
    if (review || advance) yield { sample, review, advance };
    if (review) next++;
  }
  if (!stopped() && next !== requested.length)
    throw new Error(`Could not decode every sampled frame in ${clip.name}.`);
}

/** Hold one prepared bitmap ahead of the worker, as production video playback does. */
export async function* preparedTrackingSamples(
  source: Awaited<ReturnType<typeof openClip>>, clip: Clip, requested: number[], stopped: () => boolean,
) {
  const iterator = trackingSamples(source, clip, requested, stopped);
  const prefetch = new FramePrefetcher(async () => {
    const next = await iterator.next();
    if (next.done) return null;
    const bitmap = await createImageBitmap(next.value.sample.canvas);
    return { ...next.value, bitmap, close: () => bitmap.close() };
  });
  try {
    for (;;) {
      const frame = await prefetch.next();
      if (!frame) return;
      try {
        yield frame;
      } finally {
        frame.close();
      }
    }
  } finally {
    prefetch.close();
    await iterator.return(undefined);
  }
}
