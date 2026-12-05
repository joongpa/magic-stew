import { strToU8, Zip, ZipPassThrough } from "fflate";
import { activeTimes, frameKey, poseText, trainingCrop, type Clip, type Frame } from "./labels";
import { loadVideo } from "./storage";
import { openClip } from "./video";

function png(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => canvas.toBlob(blob => {
    if (blob) resolve(blob);
    else reject(new Error("Could not encode PNG."));
  }, "image/png"));
}

async function write(directory: FileSystemDirectoryHandle, name: string, contents: string | Blob) {
  const file = await directory.getFileHandle(name, { create: true });
  const stream = await file.createWritable();
  try {
    await stream.write(contents);
    await stream.close();
  } catch (error) {
    await stream.abort().catch(() => {});
    throw error;
  }
}

function zipTarget() {
  const chunks: BlobPart[] = [];
  let failure: Error | undefined;
  const zip = new Zip((error, chunk) => {
    if (error) failure = error;
    else chunks.push(chunk.slice().buffer);
  });
  return {
    async add(path: string, contents: string | Blob) {
      const file = new ZipPassThrough(path);
      zip.add(file);
      file.push(typeof contents === "string" ? strToU8(contents) : new Uint8Array(await contents.arrayBuffer()), true);
      if (failure) throw failure;
    },
    download(name: string) {
      zip.end();
      if (failure) throw failure;
      const url = URL.createObjectURL(new Blob(chunks, { type: "application/zip" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = name + ".zip";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 60_000);
    },
  };
}

export async function exportReviewed(
  destination: FileSystemDirectoryHandle | undefined, clips: Clip[], frames: ReadonlyMap<string, Frame>, progress: (count: number) => void,
) {
  const name = `cube-pose-${new Date().toISOString().replace(/[:.]/g, "-")}-${crypto.randomUUID().slice(0, 8)}`;
  const root = await destination?.getDirectoryHandle(name, { create: true });
  const archive = root ? undefined : zipTarget();
  try {
    const images = await root?.getDirectoryHandle("images", { create: true });
    const pose = await root?.getDirectoryHandle("pose", { create: true });
    const manifest = [];
    const output = document.createElement("canvas");
    const context = output.getContext("2d")!;
    for (const clip of clips) {
      const reviewed = activeTimes(clip).map(time => frames.get(frameKey(clip.id, time)))
        .filter((frame): frame is Frame => frame?.status === "reviewed");
      if (!reviewed.length) continue;
      const source = await openClip(await loadVideo(clip.id));
      try {
        let index = 0;
        for await (const sample of source.sink.canvasesAtTimestamps(reviewed.map(frame => frame.time))) {
          const frame = reviewed[index++];
          if (!sample || Math.abs(sample.timestamp - frame.time) > 0.000001)
            throw new Error(`Could not recover an approved frame from ${clip.name}.`);
          const crop = trainingCrop(frame, sample.canvas.width, sample.canvas.height);
          output.width = crop[2] - crop[0];
          output.height = crop[3] - crop[1];
          context.fillStyle = "#727272";
          context.fillRect(0, 0, output.width, output.height);
          context.drawImage(sample.canvas, -crop[0], -crop[1]);
          const stem = `${clip.id}_${Math.round(frame.time * 1e6)}`;
          const picture = await png(output);
          const labels = poseText(frame, crop);
          if (images && pose) {
            await write(images, `${stem}.png`, picture);
            await write(pose, `${stem}.txt`, labels);
          } else {
            await archive!.add(`images/${stem}.png`, picture);
            await archive!.add(`pose/${stem}.txt`, labels);
          }
          manifest.push({ stem, clipId: clip.id, video: clip.name, seconds: frame.time, crop, objects: frame.annotations.length });
          progress(manifest.length);
        }
        if (index !== reviewed.length) throw new Error(`Could not export every approved frame from ${clip.name}.`);
      } finally {
        source.close();
      }
    }
    if (!manifest.length) throw new Error("Approve at least one frame before exporting.");
    const contents = JSON.stringify({ version: 1, frames: manifest }, null, 2) + "\n";
    if (root) await write(root, "manifest.json", contents);
    else {
      await archive!.add("manifest.json", contents);
      archive!.download(name);
    }
    return { name: root ? name : name + ".zip", count: manifest.length };
  } catch (error) {
    // This directory was created for this export and contains only its partial output.
    await destination?.removeEntry(name, { recursive: true }).catch(() => {});
    throw error;
  }
}
