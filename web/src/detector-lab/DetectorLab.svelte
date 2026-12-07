<script lang="ts">
  import { onDestroy, onMount } from "svelte";
  import { openVideoFile, type VideoFileSource } from "../lib/frame-stream";
  import type { Detection, FrameResult, ModelManifest } from "../lib/detector";
  import SourceCropper from "../lib/SourceCropper.svelte";
  import { cropPixels, type SourceCrop } from "../lib/source-crop";
  import { withStickerPoints, type StickerGroup } from "../lib/sticker-groups";
  import { detectorClient } from "./session";

  // RGB equivalents of the Blender generator's BGR keypoint-mask palettes.
  const palette = ["#ffffff", "#ffff00", "#ff78ff", "#ffffff", "#f5ee00", "#f29200", "#e72001", "#65b1e3", "#50e301"];
  type Mode = "baseline" | "grouped" | "raw";
  type Point = Detection & Partial<Pick<StickerGroup, "colorScores" | "colorWeights" | "proposalCount" | "belowGateCount">>;
  type Position = { x: number; y: number };
  type NativePinchEvent = Event & { scale: number; clientX: number; clientY: number };
  type Inspection = Pick<FrameResult, "detections" | "stickerProposals" | "cube" | "roi" | "inputCrop"> & { groups: Point[] };
  const modes: { id: Mode; label: string }[] = [
    { id: "baseline", label: "Class-aware NMS" }, { id: "grouped", label: "Grouped stickers" },
    { id: "raw", label: "Raw stickers" },
  ];

  let fileName = $state("");
  let duration = $state(0);
  let sourceFps = $state(30);
  let position = $state(0);
  let visibleTime = $state<number>();
  let dimensions = $state({ width: 16, height: 9 });
  let processed = $state(0);
  let analyzedUntil = $state(0);
  let complete = $state(false);
  let status = $state("Choose a clip to preview.");
  let analyzing = $state(false);
  let sourceCrop = $state<SourceCrop>();
  let cropLoading = $state(false);
  let cropPreview = $state<{ url: string; width: number; height: number }>();
  let error = $state("");
  let backend = $state("");
  let manifest = $state<ModelManifest>();
  let result = $state.raw<Inspection>();
  let playing = $state(false);
  let mode = $state<Mode>("grouped");
  let showBoxes = $state(false);
  let hovered = $state<Point>();
  const minZoom = 0.25;
  const maxZoom = 12;
  let zoom = $state(1);
  let pan = $state<Position>({ x: 0, y: 0 });
  let dragging = $state(false);
  const pointers = new Map<number, Position>();
  let nativePinch: number | undefined;
  let stage: HTMLDivElement;
  let picture: HTMLDivElement;
  let canvas: HTMLCanvasElement;
  let source: VideoFileSource | undefined;
  let client: ReturnType<typeof detectorClient> | undefined;
  let generation = 0;
  let animation = 0;
  let previewing = false;
  let pendingPreview: number | undefined;
  let frames: number[] = [];
  const detections = new Map<number, Inspection>();
  const timeKey = (timestamp: number) => Math.round(timestamp * 1e6);
  const canConfigure = $derived(visibleTime !== undefined && !analyzing && !complete);
  const selectedCrop = $derived(cropPixels(sourceCrop, dimensions.width, dimensions.height));
  const overlayCrop = $derived(result?.inputCrop ?? { x: 0, y: 0, ...dimensions });
  const points = $derived.by((): Point[] => {
    if (!result) return [];
    if (mode === "baseline") return result.detections;
    const stickers = mode === "raw" ? result.stickerProposals ?? [] : result.groups;
    return withStickerPoints(result.detections, stickers);
  });
  const stickerCount = $derived(points.reduce((count, point) => count + Number(point.classId >= 3), 0));
  const percent = (score: number) => (score * 100).toFixed(2) + "%";
  const zoomLabel = $derived(Math.round(zoom * 100) + "%");

  function setView(nextZoom: number, x = 0, y = 0, dx = 0, dy = 0) {
    const scale = Math.min(maxZoom, Math.max(minZoom, nextZoom));
    const ratio = scale / zoom;
    const bounds = stage.getBoundingClientRect();
    const frame = picture.getBoundingClientRect();
    const maxX = Math.max(0, (frame.width * scale - bounds.width) / 2);
    const maxY = Math.max(0, (frame.height * scale - bounds.height) / 2);
    pan = {
      x: Math.min(maxX, Math.max(-maxX, x - (x - pan.x) * ratio + dx)),
      y: Math.min(maxY, Math.max(-maxY, y - (y - pan.y) * ratio + dy)),
    };
    zoom = scale;
  }

  function resetView() {
    zoom = 1;
    pan = { x: 0, y: 0 };
  }

  function zoomAt(nextZoom: number, clientX: number, clientY: number, dx = 0, dy = 0) {
    const bounds = stage.getBoundingClientRect();
    setView(nextZoom, clientX - bounds.left - bounds.width / 2, clientY - bounds.top - bounds.height / 2, dx, dy);
  }

  function scrollVideo(event: WheelEvent) {
    if (visibleTime === undefined) return;
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? stage.clientHeight : 1;
    if (event.ctrlKey || nativePinch !== undefined) {
      event.preventDefault();
      if (nativePinch === undefined && event.deltaY) {
        zoomAt(zoom * Math.exp(-event.deltaY * unit * 0.01), event.clientX, event.clientY);
      }
      return;
    }
    if (zoom <= 1 || (!event.deltaX && !event.deltaY)) return;
    event.preventDefault();
    const horizontalWheel = event.shiftKey && !event.deltaX;
    const dx = horizontalWheel ? event.deltaY : event.deltaX;
    const dy = horizontalWheel ? 0 : event.deltaY;
    setView(zoom, 0, 0, -dx * unit, -dy * unit);
  }

  function startNativePinch(event: Event) {
    if (visibleTime === undefined || pointers.size >= 2) return;
    event.preventDefault();
    nativePinch = 1;
  }

  function moveNativePinch(event: Event) {
    if (nativePinch === undefined) return;
    event.preventDefault();
    const { scale, clientX, clientY } = event as NativePinchEvent;
    if (scale > 0 && Number.isFinite(clientX) && Number.isFinite(clientY)) {
      zoomAt(zoom * scale / nativePinch, clientX, clientY);
      nativePinch = scale;
    }
  }

  function endNativePinch(event: Event) {
    if (nativePinch === undefined) return;
    event.preventDefault();
    nativePinch = undefined;
  }

  function startPointer(event: PointerEvent) {
    if (visibleTime === undefined || event.button !== 0 || pointers.size >= 2) return;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointers.size === 2) {
      for (const id of pointers.keys()) stage.setPointerCapture(id);
      dragging = true;
      hovered = undefined;
    }
  }

  function movePointer(event: PointerEvent) {
    const previous = pointers.get(event.pointerId);
    if (!previous) return;
    const x = event.clientX;
    const y = event.clientY;
    const dx = x - previous.x;
    const dy = y - previous.y;
    const other = [...pointers].find(([id]) => id !== event.pointerId)?.[1];
    if (other) {
      const startDistance = Math.hypot(previous.x - other.x, previous.y - other.y);
      const distance = Math.hypot(x - other.x, y - other.y);
      if (startDistance > 0) {
        zoomAt(zoom * distance / startDistance, (previous.x + other.x) / 2, (previous.y + other.y) / 2, dx / 2, dy / 2);
      }
    } else {
      if (!dragging) {
        if (zoom <= 1 || Math.hypot(dx, dy) < 4) return;
        stage.setPointerCapture(event.pointerId);
        dragging = true;
        hovered = undefined;
      }
      setView(zoom, 0, 0, dx, dy);
    }
    pointers.set(event.pointerId, { x, y });
  }

  function endPointer(event: PointerEvent) {
    pointers.delete(event.pointerId);
    if (!pointers.size) dragging = false;
  }

  function timestampLabel(timestamp: number): string {
    const milliseconds = Math.round(timestamp * 1000);
    const minutes = Math.floor(milliseconds / 60000);
    const seconds = ((milliseconds % 60000) / 1000).toFixed(3).padStart(6, "0");
    return minutes + ":" + seconds;
  }

  function stop() {
    playing = false;
    cancelAnimationFrame(animation);
  }

  function frameAt(timestamp: number): number {
    let low = 0, high = frames.length;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (frames[mid] <= timestamp + 0.000001) low = mid + 1;
      else high = mid;
    }
    return low - 1;
  }

  function showAt(timestamp: number) {
    pendingPreview = timestamp;
    if (!previewing) void drawPreviews();
  }

  async function drawPreviews() {
    previewing = true;
    try {
      while (pendingPreview !== undefined && source) {
        const timestamp = pendingPreview;
        const active = source;
        const token = generation;
        pendingPreview = undefined;
        // Display sampled analysis frames wherever the analysis has caught up.
        // The small offset addresses sub-microsecond decoder timestamp rounding.
        const index = frameAt(timestamp);
        const sampled = index >= 0 && (complete || timestamp <= analyzedUntil)
          ? frames[index] + 0.000002 : timestamp;
        if (visibleTime !== undefined && Math.abs(sampled - visibleTime) < 0.000003) continue;
        try {
          const preview = await active.preview(sampled);
          if (!preview) continue;
          try {
            if (token !== generation) continue;
            const { bitmap } = preview;
            if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
              canvas.width = bitmap.width;
              canvas.height = bitmap.height;
              dimensions = { width: bitmap.width, height: bitmap.height };
            }
            canvas.getContext("2d")!.drawImage(bitmap, 0, 0);
            visibleTime = preview.timestamp;
            result = detections.get(timeKey(preview.timestamp));
            hovered = undefined;
          } finally {
            preview.bitmap.close();
          }
        } catch (cause) {
          if (token === generation) {
            stop();
            error = cause instanceof Error ? cause.message : String(cause);
          }
        }
      }
    } finally {
      previewing = false;
    }
  }

  function seek(timestamp: number) {
    position = Math.max(0, Math.min(duration, timestamp));
    showAt(position);
  }

  function step(delta: number) {
    stop();
    const time = visibleTime ?? position;
    const index = frameAt(time);
    // Use exact timestamps when available, including for variable-rate video.
    const next = delta < 0 && index >= 0 && frames[index] < time - 0.000001
      ? index : index + delta;
    seek(frames[next] ?? time + delta / sourceFps);
  }

  function togglePlayback() {
    if (playing) { stop(); return; }
    if (!source) return;
    if (position >= duration) seek(0);
    playing = true;
    const start = performance.now() - position * 1000;
    let lastDraw = -Infinity;
    const tick = (now: number) => {
      if (!playing) return;
      if (now - lastDraw >= 30 || now - start >= duration * 1000) {
        seek((now - start) / 1000);
        lastDraw = now;
      }
      if (position >= duration) stop();
      else animation = requestAnimationFrame(tick);
    };
    animation = requestAnimationFrame(tick);
  }

  function releaseClip() {
    generation++;
    stop();
    closeCrop();
    pointers.clear();
    dragging = false;
    nativePinch = undefined;
    pendingPreview = undefined;
    source?.close();
    source = undefined;
    client?.close();
    client = undefined;
  }

  function closeCrop() {
    if (cropPreview) URL.revokeObjectURL(cropPreview.url);
    cropPreview = undefined;
  }

  async function editCrop() {
    if (!canConfigure || cropLoading || cropPreview) return;
    stop();
    const token = generation;
    const { width, height } = canvas;
    cropLoading = true;
    error = "";
    try {
      const scale = Math.min(1, 1280 / Math.max(width, height));
      const preview = new OffscreenCanvas(Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale)));
      preview.getContext("2d")!.drawImage(canvas, 0, 0, preview.width, preview.height);
      const blob = await preview.convertToBlob({ type: "image/png" });
      if (token === generation) cropPreview = { url: URL.createObjectURL(blob), width, height };
    } catch (cause) {
      if (token === generation) error = cause instanceof Error ? cause.message : String(cause);
    } finally {
      if (token === generation) cropLoading = false;
    }
  }

  function applyCrop(crop: SourceCrop | undefined) {
    sourceCrop = crop;
    closeCrop();
  }

  function clearAnalysis() {
    frames = [];
    detections.clear();
    processed = analyzedUntil = 0;
    result = hovered = undefined;
  }

  async function load(file: File) {
    releaseClip();
    const token = generation;
    fileName = file.name;
    clearAnalysis();
    sourceFps = 30;
    duration = position = 0;
    visibleTime = undefined;
    resetView();
    sourceCrop = undefined;
    cropLoading = analyzing = false;
    complete = false;
    backend = "";
    manifest = undefined;
    error = "";
    status = "Opening video…";
    canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    try {
      const clip = await openVideoFile(file);
      if (token !== generation) { clip.close(); return; }
      source = clip;
      duration = clip.duration;
      sourceFps = clip.sourceFps || 30;
      showAt(0);
      status = "Ready to start analysis";
    } catch (cause) {
      if (token === generation) {
        error = cause instanceof Error ? cause.message : String(cause);
        status = "Could not open video";
      }
    }
  }

  async function startAnalysis() {
    const clip = source;
    if (!clip || !canConfigure || cropLoading || cropPreview) return;
    const token = generation;
    const crop = sourceCrop;
    analyzing = true;
    error = "";
    try {
      clip.seek(0);
      status = "Loading detectors…";
      const detector = detectorClient(message => { if (token === generation) status = message; });
      client = detector;
      const { manifest: model, settings } = await detector.ready().catch(cause => {
        throw new Error(`${cause.message} The detector requires WebGPU. CPU inference is disabled.`);
      });
      if (token !== generation) return;
      manifest = model;
      backend = "WebGPU";
      status = "Analyzing frames in order…";
      for (let frame = await clip.next(); frame; frame = await clip.next()) {
        if (token !== generation) { frame.close(); return; }
        const detected = await detector.detect(frame.bitmap, settings, frames.length === 0, {
          crop: cropPixels(crop, frame.bitmap.width, frame.bitmap.height),
        });
        if (token !== generation) return;
        const { detections: points, stickerProposals, stickerGroups, cube, roi, inputCrop } = detected;
        const inspection = { detections: points, stickerProposals, cube, roi, inputCrop,
          groups: stickerGroups ?? [] };
        detections.set(timeKey(frame.timestamp), inspection);
        frames.push(frame.timestamp);
        processed = frames.length;
        analyzedUntil = frame.timestamp;
        if (visibleTime !== undefined && timeKey(visibleTime) === timeKey(frame.timestamp)) result = inspection;
      }
      if (token === generation) {
        complete = true;
        status = "Analysis complete";
        showAt(position);
      }
    } catch (cause) {
      if (token === generation) {
        clearAnalysis();
        error = cause instanceof Error ? cause.message : String(cause);
        status = "Analysis stopped";
      }
    } finally {
      if (token === generation) {
        analyzing = false;
        client?.close();
        client = undefined;
      }
    }
  }

  function changeMode(next: Mode) {
    mode = next;
    hovered = undefined;
  }

  function fileChanged(event: Event) {
    const input = event.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (file) void load(file);
    input.value = "";
  }

  onMount(() => {
    stage.addEventListener("wheel", scrollVideo, { passive: false });
    stage.addEventListener("gesturestart", startNativePinch, { passive: false });
    stage.addEventListener("gesturechange", moveNativePinch, { passive: false });
    stage.addEventListener("gestureend", endNativePinch, { passive: false });
    const resize = new ResizeObserver(() => setView(zoom));
    resize.observe(stage);
    resize.observe(picture);
    return () => {
      stage.removeEventListener("wheel", scrollVideo);
      stage.removeEventListener("gesturestart", startNativePinch);
      stage.removeEventListener("gesturechange", moveNativePinch);
      stage.removeEventListener("gestureend", endNativePinch);
      resize.disconnect();
    };
  });
  onDestroy(releaseClip);
</script>

<main>
  <header>
    <div>
      <h1>Cube Detector Lab</h1>
      <p>Inspect sticker colors and landmarks on local video.</p>
    </div>
    <label class="file-button">
      <input type="file" accept="video/*,.mkv" onchange={fileChanged} />
      Open video
    </label>
  </header>

  <div class="layout">
    <section class="player" aria-label="Video and detection overlays">
      <div class="stage" role="group" aria-label="Zoomable video" bind:this={stage} class:has-frame={visibleTime !== undefined}
        class:zoomed={zoom > 1} class:dragging
        onpointerdown={startPointer} onpointermove={movePointer} onpointerup={endPointer}
        onpointercancel={endPointer}
        onlostpointercapture={event => { if (event.target === stage) endPointer(event); }}
        onpointerleave={event => { if (!stage.hasPointerCapture(event.pointerId)) endPointer(event); }}>
        <div class="picture" bind:this={picture} style:--aspect={dimensions.width / dimensions.height}
          class:empty={visibleTime === undefined}>
          <div class="view" style:--zoom={zoom} style:--pan-x={pan.x + "px"} style:--pan-y={pan.y + "px"}>
            <canvas bind:this={canvas} aria-label="Video frame"></canvas>
            {#if selectedCrop}
              <div class="crop-mask" aria-hidden="true">
                <div style:left={selectedCrop.x / dimensions.width * 100 + "%"}
                  style:top={selectedCrop.y / dimensions.height * 100 + "%"}
                  style:width={selectedCrop.width / dimensions.width * 100 + "%"}
                  style:height={selectedCrop.height / dimensions.height * 100 + "%"}></div>
              </div>
            {/if}
            <div class="overlays"
              style:left={overlayCrop.x / dimensions.width * 100 + "%"}
              style:top={overlayCrop.y / dimensions.height * 100 + "%"}
              style:width={overlayCrop.width / dimensions.width * 100 + "%"}
              style:height={overlayCrop.height / dimensions.height * 100 + "%"}>
              {#if showBoxes && result}
                {#each [result.roi, result.cube?.box] as box, index}
                  {#if box}
                    <div class="box" class:cube-box={index === 1} style:left={box[0] / overlayCrop.width * 100 + "%"}
                      style:top={box[1] / overlayCrop.height * 100 + "%"} style:width={(box[2] - box[0]) / overlayCrop.width * 100 + "%"}
                      style:height={(box[3] - box[1]) / overlayCrop.height * 100 + "%"}
                      aria-hidden="true"></div>
                  {/if}
                {/each}
              {/if}
              {#each points as point}
                <button class="marker" class:diamond={point.classId < 3} class:active={hovered === point}
                  style:left={point.x / overlayCrop.width * 100 + "%"} style:top={point.y / overlayCrop.height * 100 + "%"}
                  style:--marker-color={palette[point.classId]} aria-label={(manifest?.classes[point.classId] ?? "Detection") + " · " + percent(point.score)}
                  onpointerenter={() => { if (!dragging) hovered = point; }}
                  onpointerleave={() => { if (hovered === point) hovered = undefined; }}
                  onfocus={() => hovered = point} onblur={() => { if (hovered === point) hovered = undefined; }}
                  onclick={() => hovered = point}>
                  <span></span>
                </button>
              {/each}
            </div>
          </div>
          {#if visibleTime === undefined}
            <div class="placeholder">
              <span class="empty-mark" aria-hidden="true"></span>
              <p>{error ? "No frame available" : fileName ? "Opening video…" : "Open a video to inspect its detections"}</p>
            </div>
          {/if}
        </div>
      </div>

      <div class="transport">
        <div class="transport-row">
          <button onclick={togglePlayback} disabled={!duration}>{playing ? "Pause" : "Play"}</button>
          <button onclick={() => step(-1)} disabled={!duration || !position} aria-label="Previous frame">−1 frame</button>
          <button onclick={() => step(1)} disabled={!duration || position >= duration} aria-label="Next frame">+1 frame</button>
          <output>{timestampLabel(visibleTime ?? position)} <span>/ {timestampLabel(duration)}</span></output>
        </div>
        <input class="timeline" type="range" min={0} max={duration || 1} step="0.001" value={position}
          aria-label="Video position" aria-valuetext={timestampLabel(position)} disabled={!duration}
          oninput={event => { stop(); seek(event.currentTarget.valueAsNumber); }} />
        <div class="progress-row">
          <span class="filename" title={fileName}>{fileName || "No video selected"}</span>
          <span>{processed ? processed + " frames analyzed" : ""}</span>
        </div>
        <div class="zoom-controls">
          <label for="view-zoom">Zoom</label>
          <input id="view-zoom" type="range" min={Math.log2(minZoom)} max={Math.log2(maxZoom)} step="any"
            value={Math.log2(zoom)} aria-valuetext={zoomLabel} disabled={visibleTime === undefined}
            oninput={event => setView(2 ** event.currentTarget.valueAsNumber)} />
          <span>{zoomLabel}</span>
          <button onclick={resetView} disabled={visibleTime === undefined || zoom === 1}>Fit</button>
        </div>
      </div>
    </section>

    <aside aria-label="Detector controls and point inspector">
      {#if visibleTime !== undefined}
        <section class="panel">
          <h2>Analysis input</h2>
          <p class="mode-note">{selectedCrop ? selectedCrop.width + " × " + selectedCrop.height + " px crop" : "Full frame"}</p>
          {#if !complete && !analyzing}
            <div class="analysis-controls">
              <button onclick={editCrop} disabled={cropLoading}>{cropLoading ? "Loading crop…" : "Crop video"}</button>
              <button class="start-analysis" onclick={startAnalysis} disabled={cropLoading}>Start analysis</button>
            </div>
          {/if}
        </section>
      {/if}
      <section class="panel">
        <h2>Sticker mode</h2>
        <div class="modes" aria-label="Sticker mode">
          {#each modes as option}
            <button aria-pressed={mode === option.id} onclick={() => changeMode(option.id)}>{option.label}</button>
          {/each}
        </div>
        <p class="mode-note">
          {#if mode === "baseline"}Suppresses overlapping detections within each class.
          {:else if mode === "grouped"}Main app mode. A 90% proposal admits each sticker. Matching proposals below 90% can contribute color evidence.
          {:else}All qualifying pre-NMS sticker proposals. Landmark suppression still applies.{/if}
        </p>
        <div class="panel-divider"></div>
        <label class="box-toggle"><input type="checkbox" bind:checked={showBoxes} /> Show cube box and pose crop</label>
        {#if showBoxes}
          <div class="box-key"><span class="cube-key">Cube box</span><span class="roi-key">Pose crop</span></div>
        {/if}
        {#if result}
          <div class="counts"><span>{stickerCount} stickers</span><span>{points.length - stickerCount} landmarks</span></div>
        {:else if analyzing || complete}
          <p class="mode-note">Waiting for analysis of this frame.</p>
        {/if}
      </section>

      <section class="panel inspector">
        <h2>Point inspector</h2>
        {#if hovered}
          <h3><span class:landmark={hovered.classId < 3} style:--marker-color={palette[hovered.classId]}></span>
            {manifest?.classes[hovered.classId] ?? "Detection"}
          </h3>
          <dl>
            <dt>Pose object/class score</dt><dd>{percent(hovered.score)}</dd>
            <dt>Keypoint presence score</dt><dd>{percent(hovered.presence)}</dd>
            <dt>Frame coordinates</dt><dd>{(hovered.x + overlayCrop.x).toFixed(1)}, {(hovered.y + overlayCrop.y).toFixed(1)}</dd>
            {#if hovered.proposalCount !== undefined}
              <dt>Proposals in group</dt><dd>{hovered.proposalCount}</dd>
              <dt>Below the sticker gate</dt><dd>{hovered.belowGateCount}</dd>
            {/if}
          </dl>
          {#if hovered.colorScores || hovered.landmarkScores}
            {@const point = hovered}
            {@const offset = point.landmarkScores ? 0 : 3}
            <table>
              <thead><tr><th>{point.landmarkScores ? "Landmark class" : "Color"}</th><th>{point.colorWeights ? "Peak score" : "Model score"}</th>
                {#if point.colorWeights}<th>Weight</th>{/if}</tr></thead>
              <tbody>
                {#each point.landmarkScores ?? point.colorScores ?? [] as score, index}
                  <tr><td><i class:landmark={offset === 0} style:--marker-color={palette[index + offset]}></i>{manifest?.classes[index + offset]}</td><td>{percent(score)}</td>
                    {#if point.colorWeights}<td>{percent(point.colorWeights[index])}</td>{/if}</tr>
                {/each}
              </tbody>
            </table>
            {#if point.colorWeights}<p class="mode-note">Weights normalize the peak scores across colors.</p>{/if}
          {/if}
        {:else}
          <p class="mode-note">Hover, tap, or focus a marker to see its class and scores.</p>
        {/if}
        {#if showBoxes && result?.cube}
          <p class="cube-score"><span>Cube bbox detector score</span><strong>{percent(result.cube.score)}</strong></p>
        {/if}
      </section>
    </aside>
  </div>

  <footer>
    <span role="status">{status}</span>
    {#if backend && manifest}
      <span>{backend} · {manifest.defaultSize}px pose input · {percent(manifest.classThresholds[3])} sticker gate</span>
    {/if}
  </footer>
  {#if error}<p class="error" role="alert">{error}</p>{/if}
</main>

{#if cropPreview}
  <SourceCropper {...cropPreview} kind="video" initial={sourceCrop}
    note="This crop applies to every frame when you start analysis."
    onapply={applyCrop} oncancel={closeCrop} />
{/if}

<style>
  :global(*) { box-sizing: border-box; }
  :global(body) { margin: 0; background: #101318; color: #f0f2f5; font: 1rem/1.45 system-ui, sans-serif; color-scheme: dark; }
  main { max-width: 1500px; margin: 0 auto; padding: clamp(1rem, 3vw, 2.5rem); }
  header { display: flex; justify-content: space-between; align-items: center; gap: 1rem; margin-bottom: 1.5rem; }
  h1, h2, h3, p { margin: 0; }
  h1 { font-size: clamp(1.65rem, 4vw, 2.4rem); letter-spacing: -.04em; line-height: 1.15; }
  header p { color: #a9b4c3; margin-top: .4rem; }
  button, input { font: inherit; }
  button, .file-button { border: 1px solid #3b4554; border-radius: .5rem; color: inherit; background: #252d38; padding: .45rem .75rem; cursor: pointer; }
  button:hover:not(:disabled), .file-button:hover { background: #354254; }
  button:disabled { opacity: .45; cursor: default; }
  :global(:focus-visible) { outline: 2px solid #86e7d8; outline-offset: 3px; }
  .file-button { position: relative; flex-shrink: 0; color: #102622; background: #86e7d8; border-color: #86e7d8; font-weight: 650; }
  .file-button:hover { background: #b0f2e8; }
  .file-button:focus-within { outline: 2px solid #fff; outline-offset: 3px; }
  .file-button input { position: absolute; inset: 0; opacity: 0; width: 100%; cursor: pointer; }
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) minmax(17rem, 21rem); align-items: start; gap: 1rem; }
  .player, .panel { min-width: 0; background: #191e26; border: 1px solid #303947; border-radius: .8rem; }
  .stage { display: grid; place-items: center; min-height: 16rem; overflow: clip; background: #080b10; border-radius: .75rem .75rem 0 0; }
  .stage.has-frame { touch-action: none; }
  .stage.zoomed { cursor: grab; }
  .stage.dragging, .stage.dragging .marker { cursor: grabbing; }
  .picture { position: relative; width: min(100%, calc(65vh * var(--aspect))); aspect-ratio: var(--aspect); isolation: isolate; }
  .picture.empty { width: 100%; aspect-ratio: 16 / 9; max-height: 58vh; }
  .view { position: absolute; left: 50%; top: 50%; width: calc(var(--zoom) * 100%); height: calc(var(--zoom) * 100%); transform: translate(calc(-50% + var(--pan-x)), calc(-50% + var(--pan-y))); }
  canvas { display: block; width: 100%; height: 100%; }
  .crop-mask, .overlays { position: absolute; pointer-events: none; }
  .crop-mask { inset: 0; overflow: hidden; }
  .crop-mask div { position: absolute; outline: 1px solid #f7d184; box-shadow: 0 0 0 200vmax #080b10a6; }
  .placeholder { position: absolute; inset: 0; display: grid; place-content: center; justify-items: center; gap: 1rem; padding: 1rem; text-align: center; color: #a9b4c3; }
  .empty-mark { width: 1.7rem; height: 1.7rem; rotate: 45deg; border: 2px solid #86e7d8; border-radius: .2rem; }
  .marker { position: absolute; display: grid; place-items: center; width: 12px; height: 12px; transform: translate(-50%, -50%); border: 0; padding: 0; border-radius: 50%; background: transparent; pointer-events: auto; }
  .marker:hover:not(:disabled), .marker.active { background: #fff4; z-index: 1; }
  .marker span { height: 5px; aspect-ratio: 1; background: var(--marker-color); border-radius: 50%; outline: 1px solid #000; }
  .marker.diamond span { height: 3px; border-radius: 0; rotate: 45deg; }
  .box { position: absolute; border: 1px dashed #86e7d8; pointer-events: none; }
  .box.cube-box { border: 1px solid #73adff; }
  .transport, .panel { padding: .95rem; }
  .transport-row, .progress-row, footer { display: flex; align-items: center; gap: .55rem; }
  .transport-row button { font-size: .875rem; }
  output { margin-left: auto; white-space: nowrap; font-variant-numeric: tabular-nums; font-size: .875rem; }
  output span { color: #a9b4c3; }
  .timeline { display: block; width: 100%; margin: .75rem 0 .35rem; accent-color: #86e7d8; cursor: ew-resize; }
  .zoom-controls { display: flex; align-items: center; gap: .6rem; margin-top: .65rem; color: #c3cedb; font-size: .875rem; }
  .zoom-controls input { width: clamp(4rem, 20vw, 10rem); accent-color: #86e7d8; }
  .zoom-controls span { min-width: 3.3rem; font-variant-numeric: tabular-nums; }
  .zoom-controls button { padding: .2rem .55rem; }
  .progress-row, footer { justify-content: space-between; color: #a9b4c3; font-size: .875rem; }
  .progress-row span:last-child { white-space: nowrap; }
  .filename { overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
  aside { display: grid; gap: 1rem; }
  h2 { font-size: 1rem; margin-bottom: .7rem; }
  .modes { display: flex; flex-wrap: wrap; gap: .4rem; }
  .analysis-controls { display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .7rem; }
  .start-analysis { color: #102622; background: #86e7d8; border-color: #86e7d8; }
  .start-analysis:hover:not(:disabled) { background: #b0f2e8; }
  .modes button { font-size: .875rem; }
  .modes button[aria-pressed="true"] { background: #23453f; border-color: #559b90; color: #bdfff1; }
  .mode-note { color: #a9b4c3; margin-top: .65rem; font-size: .875rem; }
  .panel-divider { height: 1px; background: #303947; margin: .85rem 0; }
  .box-toggle { display: flex; align-items: center; gap: .45rem; cursor: pointer; font-size: .875rem; }
  .box-toggle input { accent-color: #86e7d8; }
  .box-key, .counts { display: flex; gap: .85rem; margin-top: .7rem; font-size: .875rem; color: #c3cedb; }
  .cube-key { color: #94bdff; }
  .roi-key { color: #86e7d8; }
  .inspector { min-height: 9rem; }
  h3 { display: flex; align-items: center; gap: .5rem; font-size: 1rem; text-transform: capitalize; }
  h3 span, td i { display: inline-block; width: .65rem; aspect-ratio: 1; border-radius: 50%; background: var(--marker-color); }
  h3 span.landmark, td i.landmark { border-radius: 0; rotate: 45deg; }
  dl { display: grid; grid-template-columns: 1fr auto; gap: .35rem .6rem; font-size: .875rem; }
  dt { color: #a9b4c3; }
  dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
  table { width: 100%; border-collapse: collapse; font-size: .875rem; font-variant-numeric: tabular-nums; }
  th, td { padding: .25rem 0; text-align: right; }
  th { border-bottom: 1px solid #3b4554; color: #c3cedb; font-weight: 550; }
  th:first-child, td:first-child { text-align: left; }
  td i { margin-right: .35rem; }
  .cube-score { display: flex; justify-content: space-between; gap: .5rem; margin-top: .8rem; padding-top: .8rem; border-top: 1px solid #303947; font-size: .875rem; }
  footer { margin-top: 1rem; flex-wrap: wrap; }
  .error { margin-top: .75rem; color: #ffada9; }
  @media (max-width: 850px) {
    .layout { grid-template-columns: 1fr; }
    aside { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 540px) {
    aside { grid-template-columns: 1fr; }
    .transport-row { flex-wrap: wrap; }
    .stage { min-height: 12rem; }
  }
</style>
