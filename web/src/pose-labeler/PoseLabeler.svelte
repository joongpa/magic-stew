<script lang="ts">
  import { onMount } from "svelte";
  import { SvelteMap } from "svelte/reactivity";
  import { detectorClient } from "../detector-lab/session";
  import { COLORS, LABELS, type Box, type InferenceBackend } from "../lib/detector";
  import { hasWebGpuAdapter } from "../lib/runtime-config";
  import { timecode, trimRange } from "../lib/solve-range";
  import { exportReviewed } from "./export";
  import FrameEditor from "./FrameEditor.svelte";
  import { activeTimes, canRefreshModelDraft, canRetryEmptyDraft, draftFrame, frameKey, limit, needsFirstPass, needsTrackedDraft, retrySettings, reviewTarget, type Annotation, type Clip, type Frame } from "./labels";
  import { addClip, loadVideo, loadWorkspace, saveClips, saveFrame, saveFrames } from "./storage";
  import { openClip, preparedTrackingSamples, sampleClip } from "./video";
  import "./style.css";

  type BatchAction = "sample" | "first" | "retry";
  type Location = { clipId: string; time: number };
  type History = { undo: Frame[]; redo: Frame[] };
  const empty: Annotation[] = [];
  const cursorKey = "cube-pose-labeler-cursor";
  const history = new Map<string, History>();

  let clips = $state.raw<Clip[]>([]);
  const frames = new SvelteMap<string, Frame>();
  let clipId = $state("");
  let index = $state(0);
  let mode = $state<"trim" | "review">("trim");
  let loaded = $state(false);
  let saving = $state(false);
  let busy = $state<"import" | "samples" | "detector" | "retry" | "export">();
  let stop = false;
  let status = $state("");
  let error = $state("");
  let frameNotice = $state<{ key: string; text: string }>();
  let image = $state.raw<ImageBitmap>();
  let imageKey = $state("");
  let sourceUrl = $state("");
  let video = $state<HTMLVideoElement>();
  let trimTime = $state(0);
  let selected = $state<number | null>(null);
  let classId = $state(0);
  let boxes = $state(false);
  let crop = $state(false);
  let showCube = $state(true);
  let drawRoiKey = $state("");
  let zoom = $state(1);
  let batchFps = $state(10);
  let filePicker: HTMLInputElement;
  let cachedFile: { id: string; value: Promise<File> } | undefined;
  let preview: { id: string; value: Promise<Awaited<ReturnType<typeof openClip>>> } | undefined;
  let preferredBackend: InferenceBackend | undefined;
  let detectorBackend = $state<InferenceBackend>();
  let cpuReason = $state("");
  let model: { client: ReturnType<typeof detectorClient>; ready: ReturnType<ReturnType<typeof detectorClient>["ready"]> } | undefined;

  const clip = $derived(clips.find(item => item.id === clipId));
  const times = $derived(clip ? activeTimes(clip) : []);
  const selectedNeedsFirstPass = $derived(!!clip && (!times.length ||
    times.some(time => needsTrackedDraft(frames.get(frameKey(clipId, time)), clip!.range.start))));
  const selectedCanRerun = $derived(!selectedNeedsFirstPass &&
    times.some(time => canRefreshModelDraft(frames.get(frameKey(clipId, time)))));
  const time = $derived(times[index]);
  const key = $derived(time === undefined ? "" : frameKey(clipId, time));
  const frame = $derived<Frame>(frames.get(key) ?? { clipId, time, status: "draft", annotations: empty });
  const currentNotice = $derived(mode === "review" && frameNotice?.key === key ? frameNotice.text : "");
  const target = $derived(reviewTarget(frame));
  const drawingRoi = $derived(mode === "review" && !!key && drawRoiKey === key);
  const stickerCount = $derived(frame.annotations.filter(annotation => annotation.classId >= 3).length);
  const point = $derived(selected === null ? undefined : frame.annotations[selected]);
  const canEdit = $derived(mode === "review" && !!key && imageKey === key && !busy && !saving);
  const queue = $derived(clips.flatMap(item => activeTimes(item).map(time => ({ clipId: item.id, time, trimStart: item.range.start }))));
  const totals = $derived.by(() => {
    let reviewed = 0, skipped = 0, awaitingFirstPass = 0, retrack = 0, retryable = 0;
    for (const slot of queue) {
      const saved = frames.get(frameKey(slot.clipId, slot.time));
      if (saved?.status === "reviewed") reviewed++;
      if (saved?.status === "skipped") skipped++;
      if (needsFirstPass(saved)) awaitingFirstPass++;
      else if (needsTrackedDraft(saved, slot.trimStart)) retrack++;
      if (canRetryEmptyDraft(saved)) retryable++;
    }
    return { reviewed, skipped, awaitingFirstPass, retrack, retryable, remaining: queue.length - reviewed - skipped };
  });
  const frameBadge = $derived(frame.status === "reviewed" ? "Approved" :
    frame.status === "skipped" ? "Skipped" :
    needsFirstPass(frames.get(key)) ? "Awaiting first pass" :
    frame.roi === undefined ? "Manual draft" : frame.lowerScores ? "Lower-score draft" : "Model draft");
  const picker = (window as Window & {
    showDirectoryPicker?: (options: { mode: "readwrite"; id: string }) => Promise<FileSystemDirectoryHandle>;
  }).showDirectoryPicker;

  const message = (error: unknown) => error instanceof Error ? error.message : String(error);

  function file(id: string) {
    if (cachedFile?.id !== id) cachedFile = { id, value: loadVideo(id) };
    const current = cachedFile;
    return current.value.catch(error => {
      if (cachedFile === current) cachedFile = undefined;
      throw error;
    });
  }

  function decoder(id: string) {
    if (preview?.id !== id) {
      closePreview();
      preview = { id, value: file(id).then(openClip) };
    }
    const current = preview;
    return current.value.catch(error => {
      if (preview === current) preview = undefined;
      throw error;
    });
  }

  function closePreview() {
    if (preview) void preview.value.then(source => source.close()).catch(() => {});
    preview = undefined;
  }

  onMount(() => {
    let active = true;
    void loadWorkspace().then(workspace => {
      if (!active) return;
      clips = workspace.clips;
      for (const frame of workspace.frames) record(frame);
      batchFps = clips[0]?.fps ?? 10;
      let cursor: Location | undefined;
      try { cursor = JSON.parse(localStorage.getItem(cursorKey) ?? "null") ?? undefined; } catch { /* optional cursor */ }
      const saved = cursor;
      const resume = clips.find(item => item.id === saved?.clipId);
      if (resume && saved && activeTimes(resume).includes(saved.time)) go(saved);
      else if (!firstPending()) clipId = clips[0]?.id ?? "";
      loaded = true;
    }).catch(cause => error = "Could not open workspace. " + message(cause));
    return () => {
      active = false;
      stop = true;
      closePreview();
      closeModel();
      image?.close();
    };
  });

  $effect(() => {
    if (!clipId || mode !== "trim") return;
    let active = true;
    let url = "";
    sourceUrl = "";
    void file(clipId).then(source => {
      if (!active) return;
      url = sourceUrl = URL.createObjectURL(source);
    }).catch(cause => { if (active) error = message(cause); });
    return () => {
      active = false;
      if (url) URL.revokeObjectURL(url);
    };
  });

  $effect(() => {
    if (mode !== "review" || !key) {
      closePreview();
      return;
    }
    const target = key, seconds = time;
    let active = true;
    void decoder(clipId).then(async source => {
      if (!active) return;
      const sample = await source.sink.getCanvas(seconds);
      if (!active) return;
      if (!sample || Math.abs(sample.timestamp - seconds) > 0.000001) throw new Error("This sampled frame could not be decoded.");
      const bitmap = await createImageBitmap(sample.canvas);
      if (!active) {
        bitmap.close();
        return;
      }
      image?.close();
      image = bitmap;
      imageKey = target;
    }).catch(cause => { if (active) error = message(cause); });
    return () => { active = false; };
  });

  function choose(item: Clip, inMode = mode) {
    drawRoiKey = "";
    clipId = item.id;
    index = 0;
    selected = null;
    trimTime = item.range.start;
    mode = activeTimes(item).length ? inMode : "trim";
  }

  function go(slot: Location) {
    drawRoiKey = "";
    const item = clips.find(candidate => candidate.id === slot.clipId);
    if (!item) return;
    const next = activeTimes(item).indexOf(slot.time);
    if (next < 0) return;
    clipId = slot.clipId;
    index = next;
    selected = null;
    mode = "review";
    try { localStorage.setItem(cursorKey, JSON.stringify(slot)); } catch { /* optional cursor */ }
  }

  function firstPending(onlyClipId?: string) {
    const candidates = onlyClipId ? queue.filter(candidate => candidate.clipId === onlyClipId) : queue;
    const slot = candidates.find(candidate => {
      const saved = frames.get(frameKey(candidate.clipId, candidate.time));
      return !saved || saved.status === "draft";
    });
    if (slot) go(slot);
    else if (candidates.length) go(candidates[0]);
    return candidates.length > 0;
  }

  function navigate(offset: number, pending = false) {
    const current = queue.findIndex(slot => frameKey(slot.clipId, slot.time) === key);
    if (current < 0) {
      firstPending();
      return;
    }
    if (!pending) {
      const next = limit(current + offset, 0, queue.length - 1);
      if (next !== current) go(queue[next]);
      return;
    }
    for (let next = current + 1; next < queue.length; next++) {
      const slot = queue[next];
      const state = frames.get(frameKey(slot.clipId, slot.time))?.status;
      if (!state || state === "draft") {
        go(slot);
        return;
      }
    }
    // Continue at any unfinished frame earlier in the queue.
    for (let next = 0; next < current; next++) {
      const slot = queue[next];
      const state = frames.get(frameKey(slot.clipId, slot.time))?.status;
      if (!state || state === "draft") {
        go(slot);
        return;
      }
    }
    status = "Review complete.";
  }

  async function importVideos(list: FileList | null) {
    if (!list?.length || busy || saving) return;
    const files = [...list];
    busy = "import";
    error = "";
    const failed: string[] = [];
    let imported = 0;
    try {
      for (const source of files) {
        status = `Opening ${source.name}…`;
        try {
          const opened = await openClip(source);
          const { duration } = opened;
          opened.close();
          const item: Clip = {
            id: `${Date.now()}-${crypto.randomUUID().slice(0, 12)}`,
            name: source.name, duration, range: { start: 0, end: duration }, fps: batchFps, plan: null,
          };
          await addClip(item, source);
          clips = [...clips, item];
          imported++;
          if (!clipId) choose(item, "trim");
        } catch (cause) {
          failed.push(`${source.name}: ${message(cause)}`);
        }
      }
      status = `Imported ${imported} ${imported === 1 ? "video" : "videos"}.`;
      if (imported && navigator.storage?.persist) void navigator.storage.persist().catch(() => {});
      error = failed.join("\n");
    } finally {
      busy = undefined;
      filePicker.value = "";
    }
  }

  async function updateClip(item: Clip) {
    if (saving || busy) return;
    saving = true;
    error = "";
    try {
      await saveClips([item]);
      clips = clips.map(other => other.id === item.id ? item : other);
      index = 0;
    } catch (cause) {
      error = "Could not save trim settings. " + message(cause);
    } finally {
      saving = false;
    }
  }

  function setTrim(edge: "start" | "end", value: number) {
    if (!clip) return;
    const range = trimRange(clip.range, edge, value, clip.duration, 1000);
    void updateClip({ ...clip, range });
  }

  function seek(seconds: number) {
    if (video && clip && Number.isFinite(seconds)) video.currentTime = limit(seconds, 0, clip.duration);
  }

  async function setBatchRate(value: number) {
    if (busy || saving || !Number.isFinite(value)) return;
    const nextRate = limit(value, 1, 60);
    saving = true;
    error = "";
    try {
      const next = clips.map(item => item.fps === nextRate ? item : { ...item, fps: nextRate });
      await saveClips(next);
      clips = next;
      batchFps = nextRate;
      if (clip && !times.length) mode = "trim";
    } catch (cause) {
      error = "Could not apply the sample rate to every clip. " + message(cause);
    } finally {
      saving = false;
    }
  }

  function record(next: Frame) {
    frames.set(frameKey(next.clipId, next.time), next);
  }

  function openModel() {
    if (!model) {
      const client = detectorClient(progress => {
        if (busy && !stop) status = progress;
      });
      model = { client, ready: client.ready(preferredBackend) };
    }
    return model;
  }

  function closeModel() {
    model?.client.close();
    model = undefined;
    detectorBackend = undefined;
  }

  function useCpu(cause: unknown) {
    cpuReason = message(cause);
    closeModel();
    preferredBackend = "wasm";
    if (!stop) status = "GPU detector failed. Retrying on the CPU…";
  }

  async function readyModel() {
    if (!preferredBackend) {
      preferredBackend = await hasWebGpuAdapter(navigator.gpu) ? "webgpu" : "wasm";
      if (preferredBackend === "wasm") cpuReason = "The browser did not provide a WebGPU adapter.";
    }
    const load = async () => {
      const { client, ready } = openModel();
      const { backend, settings } = await ready;
      if (detectorBackend !== backend) detectorBackend = backend;
      return { client, settings };
    };
    try {
      return await load();
    } catch (cause) {
      if (preferredBackend !== "webgpu") throw cause;
      useCpu(cause);
      return load();
    }
  }

  async function detect(
    source: ImageBitmap | HTMLCanvasElement | OffscreenCanvas,
    { resetTracking = true, excludedCubeBoxes = [], lowerScores = false, preserveTracking = false, trackingOnly = false, manualRoi }:
      { resetTracking?: boolean; excludedCubeBoxes?: Box[]; lowerScores?: boolean; preserveTracking?: boolean; trackingOnly?: boolean; manualRoi?: Box } = {},
    prepared?: ImageBitmap,
  ) {
    let owned = prepared;
    const run = async () => {
      const { client, settings } = await readyModel();
      const bitmap = owned ?? await createImageBitmap(source);
      owned = undefined;
      return client.detect(bitmap, lowerScores ? retrySettings(settings) : settings, resetTracking,
        { inspectPose: false, excludedCubeBoxes, preserveTracking, trackingOnly, manualRoi });
    };
    try {
      return await run();
    } catch (cause) {
      if (preferredBackend !== "webgpu") throw cause;
      useCpu(cause);
      return await run();
    } finally {
      owned?.close();
    }
  }

  async function* draftsForClip(item: Clip, requested: number[], lowerScores: boolean, stopped: () => boolean) {
    const source = await openClip(await file(item.id));
    try {
      if (lowerScores) {
        let index = 0;
        for await (const sample of source.sink.canvasesAtTimestamps(requested)) {
          if (stopped()) return;
          const time = requested[index++];
          if (!sample || Math.abs(sample.timestamp - time) > 0.000001)
            throw new Error(`Could not recover a sampled frame in ${item.name}.`);
          const excludedCubeBoxes = frames.get(frameKey(item.id, time))?.excludedCubeBoxes ?? [];
          const result = await detect(sample.canvas, { excludedCubeBoxes, lowerScores: true });
          yield draftFrame(item.id, time, result, sample.canvas.width, sample.canvas.height, excludedCubeBoxes, true);
        }
        if (!stopped() && index !== requested.length)
          throw new Error(`Could not decode every sampled frame in ${item.name}.`);
        return;
      }

      let resetTracking = true;
      let index = 0;
      for await (const { sample, review, advance, bitmap } of preparedTrackingSamples(source, item, requested, stopped)) {
        if (stopped()) break;
        const result = await detect(sample.canvas, { resetTracking, preserveTracking: !advance, trackingOnly: !review }, bitmap);
        if (advance) resetTracking = false;
        if (review) {
          const draft = draftFrame(item.id, requested[index++], result, sample.canvas.width, sample.canvas.height);
          yield { ...draft, trackedFrom: item.range.start };
        }
      }
    } finally {
      source.close();
    }
  }

  async function prepare(action: BatchAction) {
    if (busy || saving || !clips.length || (action === "first" && !clip)) return;
    const lowerScores = action === "retry";
    const onlyClipId = action === "first" ? clipId : undefined;
    const rerun = action === "first" && selectedCanRerun;
    const scopedClips = () => onlyClipId ? clips.filter(item => item.id === onlyClipId) : clips;
    const scopedQueue = () => onlyClipId ? queue.filter(slot => slot.clipId === onlyClipId) : queue;
    const remainingFirstPass = () => scopedQueue().filter(slot => needsFirstPass(frames.get(frameKey(slot.clipId, slot.time)))).length;
    busy = action === "sample" ? "samples" : "detector";
    error = "";
    stop = false;
    const shouldWarm = action === "retry" ? totals.retryable > 0 :
      action === "first" && (selectedNeedsFirstPass || rerun);
    // Decode sample timestamps while the detector fetches and initializes the models.
    const warmup = shouldWarm ? readyModel().catch(() => undefined) : undefined;
    try {
      for (const item of lowerScores ? [] : scopedClips()) {
        if (stop) break;
        if (activeTimes(item).length) continue;
        status = `Sampling ${item.name} at ${item.fps} fps…`;
        const source = await openClip(await file(item.id));
        try {
          const next = await sampleClip(source.samples, item, () => stop);
          if (!next) break;
          if (!next.length) {
            error += `${error ? "\n" : ""}${item.name}: no frames in the trim range.`;
            continue;
          }
          const sampled = { ...item, plan: { range: item.range, fps: item.fps, times: next } };
          await saveClips([sampled]);
          clips = clips.map(other => other.id === item.id ? sampled : other);
        } finally {
          source.close();
        }
      }
      const pendingFrame = (id: string, time: number, trimStart: number) => {
        const saved = frames.get(frameKey(id, time));
        if (lowerScores) return canRetryEmptyDraft(saved);
        return rerun ? canRefreshModelDraft(saved) : needsTrackedDraft(saved, trimStart);
      };
      const total = scopedQueue().filter(slot => pendingFrame(slot.clipId, slot.time, slot.trimStart)).length;
      let count = 0, noCube = 0, noPose = 0;
      if (action !== "sample" && !stop && total) {
        await warmup;
        for (const item of scopedClips()) {
          if (stop) break;
          const pending = activeTimes(item).filter(time => pendingFrame(item.id, time, item.range.start));
          if (!pending.length) continue;
          const progress = () => `${lowerScores ? "Retrying drafts" : "Tracking clip"} · ${count} / ${total} drafts saved · ${item.name}`;
          status = progress();
          let awaitingSave: Frame[] = [];
          let lastSave = performance.now();
          const flush = async () => {
            if (!awaitingSave.length) return;
            const batch = awaitingSave;
            awaitingSave = [];
            await saveFrames(batch);
            for (const draft of batch) {
              if (!draft.roi) noCube++;
              else if (!draft.annotations.length) noPose++;
              record(draft);
            }
            count += batch.length;
            lastSave = performance.now();
            status = progress();
          };
          try {
            for await (const draft of draftsForClip(item, pending, lowerScores, () => stop)) {
              awaitingSave.push(draft);
              if (awaitingSave.length >= 8 || performance.now() - lastSave >= 1000) await flush();
            }
          } finally {
            await flush();
          }
        }
      }
      if (stop) status = rerun ? `Paused. ${count} of ${total} drafts refreshed.` :
        `Paused. ${remainingFirstPass()} sampled frames still awaiting first pass.`;
      else if (action === "sample") status = `${queue.length} sampled frames available. ${totals.awaitingFirstPass} awaiting first pass.`;
      else if (!count) status = lowerScores ? "No empty model drafts to retry." : "No sampled drafts awaiting tracked detection.";
      else {
        const withLabels = count - noCube - noPose;
        status = `${withLabels} of ${count} frames have draft labels. ${noCube} without a cube box. ${noPose} with a cube box and zero pose objects.`;
      }
    } catch (cause) {
      error += `${error ? "\n" : ""}${message(cause)}\n${remainingFirstPass()} sampled frames still awaiting first pass.`;
      status = "";
      closeModel();
    } finally {
      busy = undefined;
      if (mode === "trim" || !key) firstPending(onlyClipId);
    }
  }

  async function changeFrame(next: Frame, success?: () => void) {
    if (!canEdit) return;
    saving = true;
    error = "";
    try {
      await saveFrame(next);
      record(next);
      success?.();
    } catch (cause) {
      error = "Could not save this frame. " + message(cause);
    } finally {
      saving = false;
    }
  }

  function edits() {
    let entry = history.get(key);
    if (!entry) {
      entry = { undo: [], redo: [] };
      history.set(key, entry);
    }
    return entry;
  }

  function remember(entry: History, previous: Frame) {
    entry.undo.push(previous);
    if (entry.undo.length > 30) entry.undo.shift();
    entry.redo = [];
  }

  function edit(annotations: Annotation[]) {
    const previous = frame;
    const entry = edits();
    void changeFrame({ ...frame, annotations, status: "draft", edited: true }, () => remember(entry, previous));
  }

  function toggleRoiDrawing() {
    if (!canEdit) return;
    drawRoiKey = drawingRoi ? "" : key;
    selected = null;
    frameNotice = undefined;
  }

  async function retryCube(action: "reject" | "reset" | "detect" | "lower" | "manual" = "reject", drawnRoi?: Box) {
    if (!canEdit || !image || !clip || (action === "reject" && !target) || (action === "manual" && !drawnRoi)) return;
    drawRoiKey = "";
    const previous = frame;
    const entry = edits();
    const manualRoi = drawnRoi ?? (action === "lower" && previous.roiSource === "manual" ? previous.roi ?? undefined : undefined);
    const excludedCubeBoxes = action === "reset" || manualRoi ? [] : [...previous.excludedCubeBoxes ?? []];
    if (action === "reject" && target) excludedCubeBoxes.push(target);
    const lowerScores = action === "lower" || (action === "reject" && !!previous.lowerScores);
    const source = image;
    busy = "retry";
    stop = false;
    error = "";
    status = manualRoi ? "Running pose inference in the manual ROI…" :
      action === "reject" ? "Searching for another cube…" : "Running detector on this frame…";
    frameNotice = undefined;
    try {
      let next: Frame | undefined;
      if (action === "detect" || action === "reset") {
        for await (const draft of draftsForClip(clip, [previous.time], false, () => stop)) next = draft;
      } else {
        const result = await detect(source, { excludedCubeBoxes, lowerScores, manualRoi });
        next = draftFrame(previous.clipId, previous.time, result, source.width, source.height, excludedCubeBoxes, lowerScores);
      }
      if (!next) return;
      await saveFrame(next);
      record(next);
      remember(entry, previous);
      selected = null;
      showCube = true;
      frameNotice = {
        key,
        text: manualRoi ? `Pose inference in the manual ROI found ${next.annotations.length} objects.` :
          !next.roi ? "The cube detector found no box." :
          next.annotations.length ? `Cube box and pose draft updated. ${next.annotations.length} objects.` :
          "The cube detector found a box. No pose objects passed the score and keypoint-presence gates.",
      };
    } catch (cause) {
      closeModel();
      error = (manualRoi ? "Could not run pose inference in the manual ROI. " : "Could not retry cube acquisition. ") + message(cause);
    } finally {
      status = "";
      busy = undefined;
    }
  }

  function undo(redo = false) {
    const entry = edits();
    const from = redo ? entry.redo : entry.undo, to = redo ? entry.undo : entry.redo;
    const snapshot = from.at(-1);
    const previous = frame;
    if (!snapshot) return;
    void changeFrame(snapshot, () => {
      from.pop();
      to.push(previous);
      selected = null;
    });
  }

  function modifyPoint(changes: Partial<Annotation>) {
    if (!point || selected === null) return;
    edit(frame.annotations.map((annotation, i) => i === selected ? { ...annotation, ...changes } : annotation));
  }

  function assign(next: number) {
    classId = next;
    if (point && point.classId !== next) modifyPoint({ classId: next, score: undefined, presence: undefined });
  }

  function removePoint() {
    if (!point) return;
    const next = frame.annotations.filter((_, i) => i !== selected);
    selected = null;
    edit(next);
  }

  function finish(next: Frame["status"], allowEmpty = false) {
    if (next === "reviewed" && !frame.annotations.length && !allowEmpty && frame.status !== "reviewed") {
      status = "Empty frame. Use Shift+Enter to approve it, or S to skip it.";
      return;
    }
    void changeFrame({ ...frame, status: next }, () => {
      if (next !== "draft") navigate(1, true);
    });
  }

  async function writeDataset() {
    if (busy || saving || !totals.reviewed) return;
    busy = "export";
    error = "";
    try {
      const folder = await picker?.call(window, { mode: "readwrite", id: "cube-pose-dataset" });
      const total = totals.reviewed;
      const result = await exportReviewed(folder, clips, frames, count => status = `Exporting ${count} / ${total}…`);
      status = `Exported ${result.count} reviewed ${result.count === 1 ? "frame" : "frames"} to ${result.name}.`;
    } catch (cause) {
      if (!(cause instanceof DOMException && cause.name === "AbortError")) error = message(cause);
    } finally {
      busy = undefined;
    }
  }

  function handleKeys(event: KeyboardEvent) {
    if (!loaded || busy || saving || event.defaultPrevented || event.isComposing) return;
    if (event.target instanceof HTMLElement && event.target.closest("input, select, textarea, [contenteditable]")) return;
    const hotkey = event.key.toLowerCase();
    if (mode === "trim") {
      if (!video) return;
      if (hotkey === "[") setTrim("start", video.currentTime);
      else if (hotkey === "]") setTrim("end", video.currentTime);
      else if (hotkey === "arrowleft" || hotkey === "arrowright")
        seek(video.currentTime + (hotkey === "arrowleft" ? -1 : 1) * (event.shiftKey ? 1 : 0.1));
      else if (hotkey === " " && !(event.target instanceof HTMLButtonElement)) {
        if (video.paused) void video.play().catch(cause => error = message(cause));
        else video.pause();
      } else return;
      event.preventDefault();
      return;
    }
    if ((event.ctrlKey || event.metaKey) && hotkey === "z" && canEdit) undo(event.shiftKey);
    else if (event.ctrlKey || event.metaKey || event.altKey) return;
    else if (hotkey === "arrowleft" || hotkey === "a") navigate(event.shiftKey ? -10 : -1);
    else if (hotkey === "arrowright" || hotkey === "d") navigate(event.shiftKey ? 10 : 1);
    else if (hotkey === "j") navigate(1, true);
    else if (hotkey === "b") boxes = !boxes;
    else if (hotkey === "c") crop = !crop;
    else if (hotkey === "x") showCube = !showCube;
    else if (hotkey === "f") zoom = 1;
    else if (hotkey === "+" || hotkey === "=") zoom = limit(zoom * 1.5, 1, 8);
    else if (hotkey === "-") zoom = limit(zoom / 1.5, 1, 8);
    else if (hotkey === "escape") {
      drawRoiKey = "";
      selected = null;
    }
    else if (!canEdit) return;
    else if (hotkey === "m" && !event.repeat) toggleRoiDrawing();
    else if (hotkey >= "1" && hotkey <= "9") assign(Number(hotkey) - 1);
    else if ((hotkey === "q" || hotkey === "e") && frame.annotations.length) {
      const count = frame.annotations.length;
      const offset = hotkey === "q" ? -1 : 1;
      selected = ((selected ?? (offset === 1 ? -1 : 0)) + offset + count) % count;
    }
    else if (hotkey === "v" && point) modifyPoint({ visibility: point.visibility === 1 ? 2 : 1 });
    else if (hotkey === "delete" || hotkey === "backspace") {
      if (event.shiftKey && frame.annotations.length) {
        selected = null;
        edit([]);
      } else removePoint();
    }
    else if (hotkey === "r" && !event.repeat) void retryCube(event.shiftKey ? "reset" : "reject");
    else if (hotkey === "s" && !event.repeat) finish("skipped");
    else if (hotkey === "u" && !event.repeat) finish("draft");
    else if (hotkey === "enter" && !event.repeat && !(event.target instanceof HTMLButtonElement)) finish("reviewed", event.shiftKey);
    else return;
    event.preventDefault();
  }
</script>

<svelte:window onkeydown={handleKeys} />

<header class="masthead">
  <div class="heading">
    <span class="mark" aria-hidden="true">⦿</span>
    <h1>Cube Pose Labeler</h1>
  </div>
  <div class="header-actions">
    <input type="file" multiple accept="video/*,.mkv,.mov,.mp4,.webm" hidden bind:this={filePicker}
      onchange={event => void importVideos(event.currentTarget.files)} />
    <button disabled={!loaded || !!busy || saving} onclick={() => filePicker.click()}>Add videos</button>
    <button class="primary" disabled={!totals.reviewed || !!busy || saving} onclick={writeDataset}>Export reviewed</button>
  </div>
</header>

<div class="workspace">
  <aside class="queue" aria-label="Video queue">
    <div class="section-head">
      <h2>Videos</h2>
      <span>{clips.length}</span>
    </div>
    {#if clips.length}
      <ul class="clips">
        {#each clips as item (item.id)}
          {@const sampled = activeTimes(item)}
          {@const done = sampled.filter(time => frames.get(frameKey(item.id, time))?.status === "reviewed").length}
          <li>
            <button class:current={item.id === clipId} disabled={!!busy || saving} onclick={() => choose(item)}>
              <strong title={item.name}>{item.name}</strong>
              <small>{timecode(item.range.start)} – {timecode(item.range.end)} · {sampled.length ? `${done}/${sampled.length} approved` : "Needs sampling"}</small>
            </button>
          </li>
        {/each}
      </ul>
    {/if}
    <div class="batch">
      <label class="rate">Batch sample rate
        <span><input aria-label="Batch sample rate" type="number" min="1" max="60" step="0.1" value={batchFps}
          disabled={!!busy || saving} onchange={event => void setBatchRate(event.currentTarget.valueAsNumber)} /> fps</span>
      </label>
      <button class="primary" disabled={(!selectedNeedsFirstPass && !selectedCanRerun) || !!busy || saving}
        title={clip ? `First pass for ${clip.name}` : undefined} onclick={() => void prepare("first")}>
        {selectedCanRerun ? "Rerun first pass" : "Run first pass"}
      </button>
      {#if clip}<small>First pass applies to the selected video.</small>{/if}
      <button disabled={!clips.length || !!busy || saving} onclick={() => void prepare("sample")}>Sample without model</button>
      <button disabled={!!busy || saving || !totals.retryable} onclick={() => void prepare("retry")}>Retry empty drafts</button>
      {#if busy === "samples" || busy === "detector"}
        <button onclick={() => { stop = true; status = "Pausing after the current operation…"; }}>Pause batch</button>
      {/if}
    </div>
    <div class="totals" aria-label="Review progress">
      {#if detectorBackend}
        <span title={detectorBackend === "wasm" ? cpuReason : undefined}>
          <strong>{detectorBackend === "webgpu" ? "WebGPU" : "CPU"}</strong> inference
        </span>
      {/if}
      <span><strong>{totals.awaitingFirstPass}</strong> awaiting first pass</span>
      {#if totals.retrack}<span><strong>{totals.retrack}</strong> ready to retrack</span>{/if}
      <span><strong>{totals.reviewed}</strong> approved</span>
      <span><strong>{totals.remaining}</strong> to review</span>
      <span><strong>{totals.skipped}</strong> skipped</span>
    </div>
  </aside>

  <main>
    {#if clip}
      <div class="toolbar">
        <div class="tabs" aria-label="Labeling stage">
          <button class:active={mode === "trim"} aria-pressed={mode === "trim"} disabled={!!busy || saving}
            onclick={() => { drawRoiKey = ""; mode = "trim"; trimTime = clip!.range.start; }}>Trim</button>
          <button class:active={mode === "review"} aria-pressed={mode === "review"} disabled={!times.length || !!busy || saving}
            onclick={() => go({ clipId, time: times[index] ?? times[0] })}>Review</button>
        </div>
        <span class="clip-title" title={clip.name}>{clip.name}</span>
        {#if mode === "review" && key}
          <span class="badge" class:approved={frame.status === "reviewed"}>{frameBadge}</span>
        {/if}
      </div>
      {#if mode === "trim"}
        <div class="trim-player">
          {#if sourceUrl}
            {#key sourceUrl}
            <video src={sourceUrl} controls muted playsinline bind:this={video} bind:currentTime={trimTime}
              aria-label="Source video preview"></video>
            {/key}
          {/if}
        </div>
        <div class="trim-controls">
          <label>Start (s) <input type="number" min="0" max={clip.duration} step="0.001" value={clip.range.start}
            disabled={!!busy || saving} onchange={event => setTrim("start", event.currentTarget.valueAsNumber)} /></label>
          <button disabled={!video || !!busy || saving} onclick={() => setTrim("start", trimTime)}>Set start <kbd>[</kbd></button>
          <button disabled={!video || !!busy || saving} onclick={() => seek(clip!.range.start)}>Go to start</button>
          <label>End (s) <input type="number" min="0" max={clip.duration} step="0.001" value={clip.range.end}
            disabled={!!busy || saving} onchange={event => setTrim("end", event.currentTarget.valueAsNumber)} /></label>
          <button disabled={!video || !!busy || saving} onclick={() => setTrim("end", trimTime)}>Set end <kbd>]</kbd></button>
          <button disabled={!video || !!busy || saving} onclick={() => seek(clip!.range.end)}>Go to end</button>
        </div>
        <div class="trim-summary">
          <span>{timecode(clip.range.end - clip.range.start)} selected · {clip.fps} fps</span>
          {#if !times.length}<span>Run the first pass or sample manually to review this range.</span>{/if}
        </div>
      {:else if key}
        <div class="review">
          <div class="editor">
            {#if image && imageKey === key}
              <FrameEditor {image} {frame} {classId} bind:selected bind:zoom {boxes} {showCube} showCrop={crop} {drawingRoi}
                disabled={!!busy || saving} {edit} drawRoi={box => void retryCube("manual", box)} />
            {:else}
              <div class="loading">Loading frame…</div>
            {/if}
          </div>
          <aside class="inspector" aria-label="Annotation tools">
            <div class="cube-tools">
              <button class:chosen={showCube} aria-pressed={showCube} onclick={() => showCube = !showCube}>{frame.roiSource === "manual" ? "Manual ROI" : frame.roiSource === "tracker" ? "Tracked ROI" : "Cube box"} <kbd>X</kbd></button>
              <button class:chosen={drawingRoi} aria-pressed={drawingRoi} disabled={!canEdit} onclick={toggleRoiDrawing}>
                {drawingRoi ? "Cancel ROI" : "Draw ROI"} <kbd>{drawingRoi ? "Esc" : "M"}</kbd>
              </button>
              {#if drawingRoi}<small role="status">Drag around the cube to regenerate this frame’s pose draft.</small>{/if}
              <button disabled={!canEdit || !target || drawingRoi} onclick={() => void retryCube()}>Reject box <kbd>R</kbd></button>
              {#if frame.roiSource === "manual"}
                <small>Pose inference from your crop</small>
              {:else if frame.roiSource === "tracker"}
                <small>ROI tracked from pose detections</small>
              {:else if frame.cube}
                <small>Cube detector score {Math.round(frame.cube.score * 100)}%</small>
              {/if}
              {#if frame.excludedCubeBoxes?.length || frame.roiSource === "manual"}
                <button disabled={!canEdit} onclick={() => void retryCube("reset")}>Reset search <kbd>⇧ R</kbd></button>
              {/if}
            </div>
            <div class="section-head"><h2>Classes</h2><span>{frame.annotations.length} objects</span></div>
            <small>{frame.annotations.length - stickerCount} landmarks · {stickerCount} stickers</small>
            {#if !frame.annotations.length && frame.status === "draft"}
              <div class="acquisition">
                {#if frame.roi === undefined}
                  <small>The detector has not run on this frame.</small>
                  <button disabled={!canEdit} onclick={() => void retryCube("detect")}>Detect this frame</button>
                {:else}
                  <small>{frame.roiSource === "manual" ? "The pose model ran in your ROI. No objects passed the gates." : frame.roiSource === "tracker" ? "The pose model ran in the tracked ROI. No objects passed the gates." : frame.roi ? "The cube detector found a box. No pose objects passed the gates." : "The cube detector found no box, so pose inference did not run."}</small>
                  {#if !frame.lowerScores}
                    <button disabled={!canEdit} onclick={() => void retryCube("lower")}>Try lower scores</button>
                  {/if}
                {/if}
              </div>
            {/if}
            <div class="classes">
              {#each LABELS as label, i}
                <button class:chosen={(point?.classId ?? classId) === i} aria-pressed={(point?.classId ?? classId) === i}
                  disabled={!canEdit} onclick={() => assign(i)}>
                  <i class:landmark={i < 3} style:background={COLORS[i]} aria-hidden="true"></i><span>{label}</span><kbd>{i + 1}</kbd>
                </button>
              {/each}
            </div>
            {#if point}
              <div class="point-tools">
                <button disabled={!canEdit} onclick={() => modifyPoint({ visibility: point!.visibility === 2 ? 1 : 2 })}>
                  {point.visibility === 2 ? "Visible" : "Occluded"} <kbd>V</kbd>
                </button>
                <button disabled={!canEdit} onclick={removePoint}>Delete</button>
                {#if point.score !== undefined}
                  <small>Model class score {Math.round(point.score * 100)}% · keypoint presence {Math.round((point.presence ?? 0) * 100)}%</small>
                {/if}
              </div>
            {/if}
            <div class="view-tools">
              <button class:chosen={boxes} aria-pressed={boxes} onclick={() => boxes = !boxes}>Boxes <kbd>B</kbd></button>
              <button class:chosen={crop} aria-pressed={crop} onclick={() => crop = !crop}>Crop <kbd>C</kbd></button>
              <button aria-label="Zoom out" onclick={() => zoom = limit(zoom / 1.5, 1, 8)}>−</button>
              <button aria-label="Fit frame" onclick={() => zoom = 1}>{Math.round(zoom * 100)}%</button>
              <button aria-label="Zoom in" onclick={() => zoom = limit(zoom * 1.5, 1, 8)}>+</button>
            </div>
          </aside>
        </div>
        <div class="timeline">
          <button aria-label="Previous sampled frame" disabled={!!busy || saving} onclick={() => navigate(-1)}>←</button>
          <input type="range" aria-label="Sampled frame" min="0" max={times.length - 1} value={index}
            disabled={!!busy || saving} oninput={event => go({ clipId, time: times[event.currentTarget.valueAsNumber] })} />
          <button aria-label="Next sampled frame" disabled={!!busy || saving} onclick={() => navigate(1)}>→</button>
          <span>{index + 1} / {times.length} · {timecode(time)}</span>
        </div>
        <div class="actions">
          <button disabled={!canEdit} onclick={() => finish("skipped")}>Skip <kbd>S</kbd></button>
          <button disabled={!canEdit} onclick={() => navigate(1, true)}>Next pending <kbd>J</kbd></button>
          {#if frame.status !== "draft"}
            <button disabled={!canEdit} onclick={() => finish("draft")}>Reopen <kbd>U</kbd></button>
          {/if}
          <button class="primary approval" disabled={!canEdit} onclick={() => finish("reviewed", true)}>
            {frame.annotations.length ? "Approve & next" : "Approve empty & next"} <kbd>{frame.annotations.length ? "Enter" : "⇧ Enter"}</kbd>
          </button>
        </div>
      {/if}
    {:else}
      <div class="empty">
        <h2>{loaded ? "Add videos to start labeling" : "Opening workspace…"}</h2>
        {#if loaded}<p>Trim each clip to the solve, then run the pose detector to draft labels for the sampled frames.</p>{/if}
      </div>
    {/if}
    {#if status || error || currentNotice}
      <div class="notice" role={error ? "alert" : "status"} class:error>{error || status || currentNotice}</div>
    {/if}
    <details class="shortcuts">
      <summary>Keyboard and mouse shortcuts</summary>
      <dl>
        <dt><kbd>[</kbd> <kbd>]</kbd></dt><dd>Set trim start and end</dd>
        <dt><kbd>Space</kbd></dt><dd>Play or pause trim preview</dd>
        <dt><kbd>←</kbd> <kbd>→</kbd> / <kbd>A</kbd> <kbd>D</kbd></dt><dd>Step through sampled frames across clips. Hold Shift to jump 10.</dd>
        <dt><kbd>Enter</kbd> / <kbd>⇧ Enter</kbd></dt><dd>Approve and advance. Use Shift for empty frames.</dd>
        <dt><kbd>S</kbd> <kbd>J</kbd> <kbd>U</kbd></dt><dd>Skip frame, jump to next pending, reopen frame</dd>
        <dt><kbd>Q</kbd> <kbd>E</kbd> <kbd>Esc</kbd></dt><dd>Cycle through objects or clear selection</dd>
        <dt><kbd>1</kbd>–<kbd>9</kbd> <kbd>V</kbd> <kbd>Delete</kbd></dt><dd>Set class, toggle visibility, delete selected object. Shift + Delete clears all.</dd>
        <dt>Click / drag</dt><dd>Add a point or drag an existing point with its box</dd>
        <dt>Shift + drag</dt><dd>Draw a new box or move an existing point independently</dd>
        <dt><kbd>M</kbd> / <kbd>Esc</kbd></dt><dd>Draw a square ROI and rerun pose, or cancel drawing</dd>
        <dt><kbd>R</kbd> / <kbd>⇧ R</kbd></dt><dd>Reject the current cube box and redraft pose, or reset the cube search</dd>
        <dt><kbd>X</kbd> <kbd>B</kbd> <kbd>C</kbd></dt><dd>Show cube boxes, editable pose boxes, or the export crop</dd>
        <dt><kbd>+</kbd> <kbd>−</kbd> <kbd>F</kbd></dt><dd>Zoom or fit. Ctrl/⌘ + scroll zooms at the cursor. Alt + drag pans.</dd>
        <dt>Ctrl/⌘ + <kbd>Z</kbd></dt><dd>Undo an annotation edit. Hold Shift to redo.</dd>
      </dl>
    </details>
  </main>
</div>
