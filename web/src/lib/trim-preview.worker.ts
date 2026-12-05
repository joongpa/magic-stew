import { ALL_FORMATS, BlobSource, CanvasSink, Input } from "mediabunny";
import { trimPreviewTimes, type TrimPreviewFrame, type TrimPreviewMessage } from "./trim-preview";

const PREVIEW_SIZE = 640;
const MAX_PREVIEW_BYTES = 64 * 1024 * 1024;
const report = (message: TrimPreviewMessage) => self.postMessage(message);

self.onmessage = async ({ data: { file, duration } }: MessageEvent<{ file: File; duration: number }>) => {
  const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
  try {
    const track = await input.getPrimaryVideoTrack();
    if (!track) throw new Error("The video has no preview track.");
    const [width, height, first] = await Promise.all([
      track.getDisplayWidth(), track.getDisplayHeight(), track.getFirstTimestamp(),
    ]);
    const scale = Math.min(1, PREVIEW_SIZE / Math.max(width, height));
    const sink = new CanvasSink(track, {
      width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)),
      fit: "contain", poolSize: 1,
    });
    const times = trimPreviewTimes(Math.max(0, first), duration);
    let frames: TrimPreviewFrame[] = [];
    let sampleIndex = 0, stride = 1, bytes = 0, lastProgress = 0;
    for await (const frame of sink.canvasesAtTimestamps(times)) {
      const index = sampleIndex++;
      if (frame && index % stride === 0 && frame.timestamp !== frames.at(-1)?.timestamp) {
        const image = await (frame.canvas as OffscreenCanvas).convertToBlob({ type: "image/jpeg", quality: 0.72 });
        frames.push({ timestamp: frame.timestamp, image });
        bytes += image.size;
        if (bytes > MAX_PREVIEW_BYTES) {
          // Thin the existing timeline and take fewer samples for the remainder.
          stride *= 2;
          frames = frames.filter((_, i) => i % 2 === 0);
          bytes = frames.reduce((sum, item) => sum + item.image.size, 0);
        }
      }
      const fraction = sampleIndex / times.length;
      if (fraction - lastProgress >= 0.02) {
        report({ type: "progress", fraction });
        lastProgress = fraction;
      }
    }
    report(frames.length ? { type: "ready", frames } : { type: "error" });
  } catch {
    report({ type: "error" });
  } finally {
    input.dispose();
  }
};
