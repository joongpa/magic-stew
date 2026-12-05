<script lang="ts">
  import { tick } from "svelte";
  import { COLORS, LABELS, type Box } from "../lib/detector";
  import { constrainBox, limit, manualPoseRoi, reviewTarget, trainingCrop, type Annotation, type Frame } from "./labels";

  let { image, frame, classId, selected = $bindable(), zoom = $bindable(), boxes, showCube, showCrop, drawingRoi, disabled, edit, drawRoi }: {
    image: ImageBitmap;
    frame: Frame;
    classId: number;
    selected: number | null;
    zoom: number;
    boxes: boolean;
    showCube: boolean;
    showCrop: boolean;
    drawingRoi: boolean;
    drawRoi: (box: Box) => void;
    disabled: boolean;
    edit: (annotations: Annotation[]) => void;
  } = $props();

  type Point = { x: number; y: number };
  type Marker = Point & { radius: number; color: string; active: boolean; label?: string };
  type Drag = {
    start: Point; end: Point; pointer: number; mode: "add" | "draw" | "move" | "point" | "resize" | "pan" | "roi";
    index?: number; corner?: number; scroll?: Point; client?: Point;
  };
  let viewport = $state<HTMLDivElement>();
  let base = $state<HTMLCanvasElement>();
  let overlay = $state<HTMLCanvasElement>();
  let availableWidth = $state(1);
  let availableHeight = $state(1);
  let drag = $state<Drag>();
  let scale = $derived(Math.max(0.01, Math.min(availableWidth / image.width, availableHeight / image.height)) * zoom);
  let preview = $derived.by(() => {
    if (!drag || drag.mode === "pan") return frame.annotations;
    const annotation = draggedAnnotation(drag);
    if (!annotation) return frame.annotations;
    const next = [...frame.annotations];
    if (drag.index === undefined) next.push(annotation);
    else next[drag.index] = annotation;
    return next;
  });

  $effect(() => {
    if (!base) return;
    base.width = image.width;
    base.height = image.height;
    base.getContext("2d")!.drawImage(image, 0, 0);
  });

  $effect(() => {
    if (!overlay) return;
    const width = Math.max(1, Math.round(image.width * scale));
    const height = Math.max(1, Math.round(image.height * scale));
    const ratio = Math.min(window.devicePixelRatio || 1, 2, 4096 / Math.max(width, height));
    overlay.width = Math.max(1, Math.round(width * ratio));
    overlay.height = Math.max(1, Math.round(height * ratio));
    const context = overlay.getContext("2d")!;
    context.scale(overlay.width / width, overlay.height / height);
    if (drawingRoi) {
      if (drag?.mode === "roi") {
        const [left, top, right, bottom] = draggedRoi(drag);
        context.fillStyle = "#090d0f60";
        context.fillRect(0, 0, width, top * scale);
        context.fillRect(0, bottom * scale, width, height - bottom * scale);
        context.fillRect(0, top * scale, left * scale, (bottom - top) * scale);
        context.fillRect(right * scale, top * scale, width - right * scale, (bottom - top) * scale);
        drawBox(context, [left, top, right, bottom], "#74eee3", false);
      }
      return;
    }
    if (showCube) {
      for (const box of frame.excludedCubeBoxes ?? []) drawBox(context, box, "#ff9275", true);
      const target = reviewTarget(frame);
      if (target) drawBox(context, target, "#74c2ff", frame.roiSource === "tracker");
    }
    if (showCrop) drawBox(context, trainingCrop({ ...frame, annotations: preview }, image.width, image.height), "#74eee3", true);
    const markers: Marker[] = [];
    for (let index = 0; index < preview.length; index++) {
      const annotation = preview[index];
      const active = index === selected || (drag?.index === undefined && drag?.mode === "draw" && index === preview.length - 1);
      const color = COLORS[annotation.classId];
      const landmark = annotation.classId < 3;
      if (boxes || active && drag?.mode === "resize" || drag?.mode === "draw" && active) {
        drawBox(context, annotation.box, color, false);
        if (active) for (const [x, y] of corners(annotation.box)) {
          context.fillStyle = color;
          context.fillRect(x * scale - 4, y * scale - 4, 8, 8);
        }
      }
      const x = annotation.x * scale, y = annotation.y * scale;
      context.beginPath();
      const radius = active ? 7 : 4;
      if (landmark) {
        const tip = radius + 1;
        context.moveTo(x, y - tip);
        context.lineTo(x + tip, y);
        context.lineTo(x, y + tip);
        context.lineTo(x - tip, y);
        context.closePath();
      } else {
        context.arc(x, y, radius, 0, Math.PI * 2);
      }
      context.strokeStyle = "#111719";
      context.lineWidth = active ? 4 : 3;
      context.stroke();
      if (annotation.visibility === 2) {
        context.fillStyle = color;
        context.fill();
      } else {
        context.strokeStyle = color;
        context.lineWidth = 1.5;
        context.stroke();
      }
      const label = landmark ? (active ? String(annotation.classId + 1) : undefined) : LABELS[annotation.classId][0];
      markers.push({ x, y, radius, color, label, active });
    }

    drawLabels(context, markers, width, height);
  });

  function drawLabels(context: CanvasRenderingContext2D, markers: Marker[], width: number, height: number) {
    const size = 17;
    const occupied: Box[] = markers.map(({ x, y, radius }) => [
      x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2,
    ]);
    const directions = [[1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1], [0, 1], [1, 1]];
    const labels = markers.filter(marker => marker.label).sort((a, b) => Number(b.active) - Number(a.active)).map(marker => {
      const { x, y, radius } = marker;
      const candidates = [radius + 13, radius + 23, radius + 34].flatMap(distance =>
        directions.map(([dx, dy]): Box => {
          const left = limit(x + dx * distance - size / 2, 1, Math.max(1, width - size - 1));
          const top = limit(y + dy * distance - size / 2, 1, Math.max(1, height - size - 1));
          return [left, top, left + size, top + size];
        }),
      );
      const box = candidates.find(([left, top, right, bottom]) =>
        occupied.every(([x0, y0, x1, y1]) => right + 1 <= x0 || x1 + 1 <= left || bottom + 1 <= y0 || y1 + 1 <= top),
      ) ?? candidates[0];
      occupied.push(box);
      return { marker, box };
    }).reverse();

    for (const { marker, box: [left, top] } of labels) {
      const cx = left + size / 2, cy = top + size / 2;
      const dx = cx - marker.x, dy = cy - marker.y;
      const fraction = Math.min(1, (marker.radius + 1) / Math.hypot(dx, dy));
      context.beginPath();
      context.moveTo(marker.x + dx * fraction, marker.y + dy * fraction);
      context.lineTo(cx, cy);
      context.strokeStyle = "#111719";
      context.lineWidth = 3;
      context.stroke();
      context.strokeStyle = marker.color;
      context.lineWidth = 1;
      context.stroke();
    }

    context.font = "bold 13px system-ui";
    context.textAlign = "center";
    context.textBaseline = "middle";
    for (const { marker, box: [left, top] } of labels) {
      context.beginPath();
      context.roundRect(left, top, size, size, 4);
      context.fillStyle = "#111719";
      context.fill();
      context.strokeStyle = marker.color;
      context.lineWidth = marker.active ? 2 : 1;
      context.stroke();
      context.fillStyle = "#ffffff";
      context.fillText(marker.label!, left + size / 2, top + size / 2 + 0.5);
    }
  }

  function drawBox(context: CanvasRenderingContext2D, [left, top, right, bottom]: Box, color: string, dashed: boolean) {
    context.strokeStyle = color;
    context.lineWidth = 1.25;
    context.setLineDash(dashed ? [6, 5] : []);
    context.strokeRect(left * scale, top * scale, (right - left) * scale, (bottom - top) * scale);
    context.setLineDash([]);
  }

  function corners([left, top, right, bottom]: Box) {
    return [[left, top], [right, top], [left, bottom], [right, bottom]];
  }

  function position(event: PointerEvent): Point {
    const rect = overlay!.getBoundingClientRect();
    return {
      x: limit((event.clientX - rect.left) * image.width / rect.width, 0, image.width),
      y: limit((event.clientY - rect.top) * image.height / rect.height, 0, image.height),
    };
  }

  function draggedRoi({ start, end }: Drag): Box {
    return manualPoseRoi([start.x, start.y, end.x, end.y], image.width, image.height);
  }

  function draggedAnnotation(action: Drag): Annotation | undefined {
    const { start, end, index, mode } = action;
    const { width, height } = image;
    if (mode === "add" || mode === "draw") {
      const basis = frame.roi ?? trainingCrop(frame, width, height);
      const radius = Math.max(4, Math.round((basis[2] - basis[0]) * 0.018));
      const draw = mode === "draw" && Math.hypot(start.x - end.x, start.y - end.y) * scale > 4;
      const box = constrainBox(draw ? [start.x, start.y, end.x, end.y] :
        [end.x - radius, end.y - radius, end.x + radius, end.y + radius], width, height);
      const x = draw ? (box[0] + box[2]) / 2 : end.x;
      const y = draw ? (box[1] + box[3]) / 2 : end.y;
      return { classId, x, y, box, visibility: 2 };
    }
    if (index === undefined) return;
    const original = frame.annotations[index];
    if (!original) return;
    if (mode === "resize") {
      const box: Box = [...original.box];
      const corner = action.corner!;
      box[corner % 2 === 0 ? 0 : 2] = corner % 2 === 0 ? Math.min(end.x, box[2] - 1) : Math.max(end.x, box[0] + 1);
      box[corner < 2 ? 1 : 3] = corner < 2 ? Math.min(end.y, box[3] - 1) : Math.max(end.y, box[1] + 1);
      return { ...original, box: constrainBox(box, width, height) };
    }
    const x = limit(original.x + end.x - start.x, 0, width);
    const y = limit(original.y + end.y - start.y, 0, height);
    const [left, top, right, bottom] = original.box;
    const dx = limit(x - original.x, -left, width - right);
    const dy = limit(y - original.y, -top, height - bottom);
    return { ...original, x, y, box: mode === "point" ? original.box : [left + dx, top + dy, right + dx, bottom + dy] };
  }

  function pointerDown(event: PointerEvent) {
    if (event.button !== 0 && event.button !== 1 || drag) return;
    const start = position(event);
    if (event.altKey || event.button === 1) {
      drag = { start, end: start, pointer: event.pointerId, mode: "pan",
        scroll: { x: viewport!.scrollLeft, y: viewport!.scrollTop }, client: { x: event.clientX, y: event.clientY } };
    } else if (drawingRoi) {
      if (disabled) return;
      drag = { start, end: start, pointer: event.pointerId, mode: "roi" };
    } else {
      const distance = (x: number, y: number) => Math.hypot(x - start.x, y - start.y) * scale;
      const active = selected === null ? undefined : frame.annotations[selected];
      const corner = boxes && active ? corners(active.box).findIndex(([x, y]) => distance(x, y) <= 7) : -1;
      let nearest = -1, best = 10;
      for (let index = 0; index < frame.annotations.length; index++) {
        const annotation = frame.annotations[index];
        const pixels = distance(annotation.x, annotation.y);
        if (pixels < best) {
          nearest = index;
          best = pixels;
        }
      }
      if (corner >= 0 && !event.shiftKey && !disabled) {
        drag = { start, end: start, pointer: event.pointerId, mode: "resize", index: selected!, corner };
      } else if (nearest >= 0) {
        selected = nearest;
        if (disabled) return;
        drag = { start, end: start, pointer: event.pointerId, mode: event.shiftKey ? "point" : "move", index: nearest };
      } else {
        selected = null;
        if (disabled) return;
        drag = { start, end: start, pointer: event.pointerId, mode: event.shiftKey ? "draw" : "add" };
      }
    }
    event.preventDefault();
    overlay!.parentElement?.focus({ preventScroll: true });
    overlay!.setPointerCapture(event.pointerId);
  }

  function pointerMove(event: PointerEvent) {
    if (drag?.pointer !== event.pointerId) return;
    if (drag.mode === "pan") {
      viewport!.scrollLeft = drag.scroll!.x + drag.client!.x - event.clientX;
      viewport!.scrollTop = drag.scroll!.y + drag.client!.y - event.clientY;
    } else {
      drag.end = position(event);
    }
  }

  function pointerUp(event: PointerEvent) {
    if (drag?.pointer !== event.pointerId) return;
    const action = { ...drag, end: position(event) };
    drag = undefined;
    if (disabled || action.mode === "pan") return;
    if (action.mode === "roi") {
      if (drawingRoi && Math.max(Math.abs(action.end.x - action.start.x), Math.abs(action.end.y - action.start.y)) * scale >= 8) {
        drawRoi(draggedRoi(action));
      }
      return;
    }
    if (action.index !== undefined && Math.hypot(action.end.x - action.start.x, action.end.y - action.start.y) * scale < 2) return;
    const annotation = draggedAnnotation(action);
    if (!annotation) return;
    const next = [...frame.annotations];
    selected = action.index ?? next.length;
    next[selected] = annotation;
    edit(next);
  }

  async function zoomAt(event: WheelEvent) {
    if (!event.ctrlKey && !event.metaKey) return;
    event.preventDefault();
    const before = overlay!.getBoundingClientRect();
    const x = (event.clientX - before.left) / before.width;
    const y = (event.clientY - before.top) / before.height;
    zoom = limit(zoom * Math.exp(-event.deltaY / 200), 1, 8);
    await tick();
    const after = overlay!.getBoundingClientRect();
    viewport!.scrollLeft += after.left + x * after.width - event.clientX;
    viewport!.scrollTop += after.top + y * after.height - event.clientY;
  }

  $effect(() => {
    if (!drawingRoi && drag?.mode === "roi") drag = undefined;
  });

  $effect(() => {
    const node = viewport;
    if (!node) return;
    node.addEventListener("wheel", zoomAt, { passive: false });
    return () => node.removeEventListener("wheel", zoomAt);
  });
</script>

<div class="viewer" bind:this={viewport} bind:clientWidth={availableWidth} bind:clientHeight={availableHeight}>
  <div class="scroll-area">
    <div class="plane" tabindex="-1" role="application" aria-label={drawingRoi ? "Draw a manual cube ROI on the frame" : "Pose annotation canvas"} style:width={`${image.width * scale}px`} style:height={`${image.height * scale}px`}>
      <canvas class="source" bind:this={base} aria-hidden="true"></canvas>
      <canvas class="overlay" bind:this={overlay} aria-hidden="true"
        onpointerdown={pointerDown} onpointermove={pointerMove} onpointerup={pointerUp} onpointercancel={() => drag = undefined}></canvas>
    </div>
  </div>
</div>

<style>
  .viewer { overflow: auto; height: 100%; background: #090d0f; overscroll-behavior: contain; }
  .scroll-area { min-width: 100%; min-height: 100%; width: max-content; display: grid; place-items: center; }
  .plane { position: relative; }
  canvas { position: absolute; inset: 0; display: block; width: 100%; height: 100%; }
  .source { pointer-events: none; }
  .overlay { cursor: crosshair; touch-action: none; }
  .plane:focus-visible .overlay { outline: 2px solid #71e3c5; outline-offset: -2px; }
</style>
