import type { Box, FrameResult, InferenceBackend, ModelManifest, Settings, WorkerRequest, WorkerResponse } from "../lib/detector";
import { hasWebGpuAdapter } from "../lib/runtime-config";
import type { PixelCrop } from "../lib/source-crop";

type Ready = Extract<WorkerResponse, { type: "ready" }>;

export function detectorClient(onProgress: (message: string) => void) {
  const baseUrl = new URL(import.meta.env.BASE_URL, location.origin).href;
  const worker = new Worker(new URL("../lib/inference.worker.ts", import.meta.url), { type: "module" });
  let pending: { kind: "ready" | "result"; resolve: (message: WorkerResponse) => void; reject: (error: Error) => void } | undefined;
  let failure: Error | undefined;
  const fail = (error: Error) => {
    failure = error;
    pending?.reject(error);
    pending = undefined;
  };
  worker.onerror = () => fail(new Error("The detector worker could not start."));
  worker.onmessage = ({ data }: MessageEvent<WorkerResponse>) => {
    if (data.type === "progress") {
      const detail = data.fraction < 1 ? ` · ${Math.round(data.fraction * 100)}%` : " · preparing";
      onProgress(data.stage + detail);
    } else if (data.type === "error") {
      fail(new Error(data.message));
    } else if (pending?.kind === data.type) {
      const request = pending;
      pending = undefined;
      request.resolve(data);
    }
  };

  function send<T extends Ready | Extract<WorkerResponse, { type: "result" }>>(
    kind: T["type"], message: WorkerRequest,
  ): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      if (failure) {
        if (message.type === "frame") message.bitmap.close();
        reject(failure);
        return;
      }
      pending = { kind, resolve: response => resolve(response as T), reject };
      try {
        worker.postMessage(message, message.type === "frame" ? [message.bitmap] : []);
      } catch (error) {
        pending = undefined;
        if (message.type === "frame") message.bitmap.close();
        reject(error);
      }
    });
  }

  const ready = async (preferredBackend?: InferenceBackend) => {
    const response = await fetch(new URL("models/detector.json", baseUrl));
    if (!response.ok || !response.headers.get("content-type")?.includes("json"))
      throw new Error("Detector files are missing. See web/README.md for setup.");
    const manifest: ModelManifest = await response.json();
    if (manifest.version !== 3 || manifest.classes.length !== 9 ||
        manifest.layout !== "NCHW-xywh-classes-keypoint" || !manifest.bbox || !manifest.tracking)
      throw new Error("The detector manifest is incompatible with this viewer.");
    const backend = preferredBackend ?? (await hasWebGpuAdapter(navigator.gpu) ? "webgpu" : "wasm");
    await send<Ready>("ready", { type: "init", baseUrl, manifest, size: manifest.defaultSize, backend });
    const settings: Settings = {
      thresholds: manifest.classThresholds, bboxThreshold: manifest.bbox.threshold,
      presenceThreshold: manifest.presenceThreshold, roiPadding: manifest.tracking.roiPadding,
    };
    return { manifest, backend, settings };
  };

  return {
    ready,
    async detect(bitmap: ImageBitmap, settings: Settings, resetTracking: boolean,
      { inspectPose = true, excludedCubeBoxes, preserveTracking, trackingOnly, manualRoi, crop }:
        { inspectPose?: boolean; excludedCubeBoxes?: Box[]; preserveTracking?: boolean; trackingOnly?: boolean; manualRoi?: Box; crop?: PixelCrop } = {},
    ): Promise<FrameResult> {
      const reply = await send<Extract<WorkerResponse, { type: "result" }>>(
        "result", { type: "frame", bitmap, settings, resetTracking, inspectPose, excludedCubeBoxes, preserveTracking, trackingOnly, manualRoi, crop },
      );
      return reply.result;
    },
    close() {
      fail(new Error("The detector session was closed."));
      worker.terminate();
    },
  };
}
