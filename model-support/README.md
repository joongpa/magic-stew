# Model support

This folder retains the nine-class YOLO pose workflow used by the browser
detector. Each detected object has one keypoint (`kpt_shape: [1, 3]`). The classes
are `corner`, `corner-edge`, `corner-edge-center`, `white`, `yellow`, `orange`,
`red`, `blue`, and `green`, in that order.

- `apply_blender_cube_moves.py`: Blender synthetic dataset generator.
- `native_motion_blur.py` and `label_raycast.py`: animation and cached label
  geometry helpers; keep these alongside the generator.
- `rendered_visibility.py`: reads object coverage from the RGB render's
  Cryptomatte passes without an extra render or optional EXR dependency.
- `sticker_visibility.py`: filters faint trails and thin slivers using clear
  connected patches and samples rendered coverage at sticker centers.
- `sticker_palette.py`: samples sticker shades and checks color separation.
- `train_yolo11n_keypoints_local.py`: YOLO11/YOLO26 pose training and dataset preparation.
- `synthetic-assets/`: scene libraries, hand assets, textures, and printed graphics.

Both scripts were restored together from commit
`4ffae0547430f4cb08cd4fbd5e3bf43ddc6457b8`, immediately before the later sticker
schema experiments. Paths now resolve relative to this folder. The current
21-class versions and the segmentation/alternative trainers are preserved in
[`../experiment-records/scripts/`](../experiment-records/scripts/).

## Environment

From the repository root:

```sh
python3 -m venv model-support/.venv
model-support/.venv/bin/python -m pip install -r model-support/requirements.txt
```

On Windows, use `model-support/.venv/Scripts/python.exe`. The generator searches
this environment first and falls back to an existing repository-root `.venv`.
Blender's embedded Python must be compatible with the installed NumPy/OpenCV
packages. Install `ffmpeg` on `PATH` for video-compression augmentation.

## Generate a dataset

With Blender available as `blender` on `PATH`, run from the repository root:

```sh
blender model-support/synthetic-assets/cube.blend --background \
  --python model-support/apply_blender_cube_moves.py -- \
  --count 100 --gpu
```

Output defaults to `model-support/data/synthetic_cube_dataset/`, with `images/`,
`pose/`, and a class manifest. Use `--output-dir` to change the destination.
Add `--no-mask-previews` after Blender's `--` to skip annotated PNGs in
`masks/`. RGB images, YOLO pose labels, and their visibility calculations are
still generated.
When resuming a dataset, the generator reads the existing metadata snapshot one
record at a time so large datasets can be appended without loading the full snapshot.

## Sticker colors and lighting

The generator samples class-specific sticker shades per cube alongside the
original reference palettes. It checks all 15 color pairs before applying the
palette. The closest pair must be at least 0.125 apart in Oklab under neutral
light and 0.110 apart under each of two moderate warm and cool channel-gain
checks. Sample metadata records the palette, RGB values and measured minimum
distances. These checks apply to material colors. Strong casts, shadows and
motion blur can still make stickers harder to distinguish in a render.

Scene lighting includes neutral daylight, mild warm and cool indoor lighting,
strong color casts, and mixed keys and fills. Mixed lighting defaults to 35%
and can be adjusted with `--mixed-lighting-probability`. Exposure, ambient
strength, and the relative color temperature of nearby lights also vary.

Pass `--dark-warm-backlight-probability 0.15` to use the dim backlit room for
about 15% of renders. This profile places a broad daylight source behind and
to one side of the cube relative to the camera. A faint 2500–3200 K ceiling
light illuminates the near side, with low ambient light and reduced exposure.
The default probability is zero. The profile is recorded in metadata as
`light.mode: dark_warm_backlight`.

### Camera white balance

Pass `--white-balance-probability 0.5` to apply white balance to half of the
training renders on average. The default is off. This uses Blender's Color
Management White Balance before the display transform, with temperature sampled
from 2400 to 20,000 K and tint from −100 to 120. Per-image metadata records the settings
under `camera_white_balance`. The scene lights and label geometry are independent
of these settings.

To compare an unaugmented control with separate temperature and tint changes,
export a gallery at the native 192×192 dataset resolution:

```sh
blender model-support/synthetic-assets/cube.blend --background \
  --python model-support/render_white_balance_samples.py -- --backend METAL
```

Use `CPU`, `CUDA`, or `OPTIX` in place of `METAL` as appropriate. Each row uses
the same render buffer and pose labels. The preview disables motion blur and
post-render camera degradation to isolate white balance. It writes
`comparison.png` and individual PNGs under `model-support/runs/white-balance-preview/`.

## Label real solve footage

Start the web dev server from the repository root:

```sh
npm --prefix web run dev
```

Open [the pose labeler](http://127.0.0.1:5173/pose-labeler/) in Chrome or Brave.
Use the port Vite prints if it selects a different one.

1. Choose **Add videos** and load the batch. In **Trim**, play or scrub each
   clip and press `[` and `]` to mark the start and end of the solve. The
   end time is exclusive. The original files are kept intact.
2. Set the **Batch sample rate** (10 fps by default), choose a video, and
   click **Run first pass**. **Rerun first pass** refreshes untouched model
   drafts in that video and preserves reviewed or manually corrected
   frames. At the start of each trim, the cube bounding-box detector
   acquires the cube. Pose detections then update the ROI for the next frame,
   and the bounding-box detector runs again if tracking is lost. Tracking
   follows the production video cadence of up to 30 fps. The review queue
   saves drafts at the selected sample rate. **Sample without model** creates
   the review queue for manual labeling. **Run first pass** also refreshes
   untouched drafts from the earlier per-frame detection workflow. The
   sidebar shows whether inference runs on WebGPU or the CPU.
3. In **Review**, use the arrow keys or `A` / `D` to step across clips,
   and hold Shift to jump 10 samples. Use `Q` / `E` to cycle through
   objects, `1`–`9` to choose or change a class, and `V` to toggle visible
   or occluded. Click to add a point. Drag to move it with its box. Use
   Shift-drag to draw a new box or move an existing point on its own. Press
   `B` to show pose boxes and drag a selected box's corners to resize it.
   If the blue box or tracked ROI is on the wrong object, press `R`.
   The tool masks that region for the cube detector and regenerates this
   frame's pose draft from the newly acquired crop using the original
   pixels. Repeat to rule out more boxes, use Shift+R to return to the
   tracked draft, or use undo to restore the previous box and annotations.
   To choose the region directly, press `M` and drag around the cube.
   Releasing runs pose inference on the square crop. Press Esc to cancel
   before releasing, or undo to restore the previous draft afterward.
4. Press Enter to approve and advance, or `S` to skip. Use Shift+Enter only
   when an empty frame should be a negative training example. Edits to an
   approved frame reopen it for review. The page includes the full shortcut
   list.
5. Choose **Export reviewed**. Select a parent folder if prompted. The
   export is saved as a new folder or downloaded as a ZIP, with square PNG
   crops in `images/`, matching nine-class
   YOLO pose labels in `pose/`, and a `manifest.json` with the source clip,
   timestamp, and crop for every image. Press `C` during review to inspect
   the export crop.

Videos, trim settings, and annotations are saved in browser storage. Return
to the same browser profile and localhost URL to resume. Changing the trim
or sample rate requires another sampling pass. Edits carry over for
timestamps in the new review queue, and export includes only approvals in
that queue. The first pass uses the production pose object/class score gates
(0.25 / 0.40 / 0.25 for landmarks and 0.90 for stickers), keypoint-presence
gates, and the separate cube bounding-box detector for ROI acquisition. A
missed acquisition leaves the frame available for manual annotation.
**Try lower scores** retries the current empty frame. **Retry empty drafts**
applies the same thresholds to empty drafts already processed by the model,
preserving edited, approved, and skipped frames. Sampled frames marked
**Awaiting first pass** use **Run first pass** or **Detect this frame**. The retry lowers the separate cube box threshold to
0.10 and the pose object/class thresholds to 0.15 / 0.25 / 0.15 for landmarks
and 0.60 for stickers. Keypoint-presence gates are unchanged. Review these
drafts for false positives.

The export can be passed to the trainer as another `--source-dir`. Use the
source clip IDs in the manifest when holding out validation footage. The
trainer's default split works per image, so it can place neighboring frames
from a solve in both splits.

## Train or prepare only

```sh
model-support/.venv/bin/python model-support/train_yolo11n_keypoints_local.py \
  --model-family yolo26 --model-size medium --device 0 --batch 12 --epochs 100
```

The trainer reads the generator's default output folder and writes prepared
datasets and training results under `model-support/runs/yolo11n_keypoints_local/`.
Use `--source-dir`, `--workdir`, or `--prepare-only` to override those choices.
It rejects other class schemas, including the archived 18/21-class experiments.
Both scripts support `--help` (after Blender's `--` for the generator).

## Animated motion blur

The generator uses temporary animated pivots and native Cycles motion blur.
Each training image requires one RGB render; the previous subframe PNG
averaging and additional directional image-blur filter have been removed from
the default path. Layer rotation composes with whole-cube rotation around the
final cube center. Hands retain their authored poses and follow their rig
pivots. Temporary parenting, actions, frame time, and render settings are
restored after each sample, including on failure.

```sh
blender model-support/synthetic-assets/cube.blend --background \
  --python model-support/apply_blender_cube_moves.py -- \
  --count 100 --motion-steps 3 --rolling-shutter-probability 0.5 \
  --rolling-exposure-fraction 0.65 0.90
```

- `--cube-rotational-blur-probability`: probability of native blur (default 1).
  Set to 0 for sharp samples.
- `--max-cube-rotational-blur-degrees`: local-layer motion scale, retaining the
  existing 1–1.5 multiplier and 30-degree cap. Whole-cube motion spans 3–8 degrees,
  capped by this argument. These angles cover the complete motion interval.
- `--motion-steps`: Cycles motion steps, 1–7 (default 3). The old
  `--cube-rotational-blur-samples` spelling is an alias; its meaning is now
  motion steps, not a number of RGB renders.
- `--blur-shutter`: total centered animation interval in Blender frames
  (default 0.5). Motion angles span this interval, so changing it alone does
  not change the blur length; the angular speed changes correspondingly.
- `--rolling-shutter-probability`: fraction of blurred samples using native
  top-to-bottom rolling shutter (default 0.5).
- `--rolling-exposure-fraction MIN MAX`: Cycles' exposure/readout balance.
  Per-row exposure is `shutter * fraction`; readout across the rendered ROI is
  `shutter * (1 - fraction)`. Smaller fractions cause more geometric distortion
  and less smearing for the same trajectory. The scan interval describes the
  **ROI**, not a full camera sensor; this avoids assigning a full sensor's
  readout duration to a tight crop.

Landmarks and sticker centers are attached to their reference source meshes.
Labels solve for each point's row exposure midpoint using the same animated
transforms and scanline timing as Cycles. Global-shutter labels retain the
reference midpoint. Occlusion is checked at capture time. Metadata retains
reference coordinates, capture time, scanline residual, exposure displacement,
and start/mid/end occlusion diagnostics. Large motion and changing visibility
are flagged; invalid scanline solutions are excluded. A blurred point has no
unique exact position: the midpoint is the explicit target convention.

Sticker masks and boxes default to the **same Cycles render** as the training
RGB image. Object Cryptomatte coverage includes motion blur, rolling shutter,
occlusion and antialiasing. Render passes are read through a temporary,
uncompressed multilayer EXR; no extra image is rendered. The temporary file is
removed after decoding and the original render settings are restored.

Sticker visibility requires a connected patch of **25 clear pixels** at the
default **192×192** output resolution. Each pixel must have at least **0.6
rendered coverage**, and the patch must contain a solid 3×3 core. This rejects
faint blur trails, disconnected specks and thin slivers even when their summed
coverage exceeds 25. Tune these gates with `--min-visible-sticker-pixels` and
`--min-sticker-pixel-coverage`; neither is a model confidence threshold or a
percentage of the sticker's area. This is a practical visibility heuristic,
not a guarantee that lighting or compression leaves the sticker recognizable.

The gate applies to visible and occluded centers alike. Coordinates still
target the row exposure midpoint. A center is visible (2) only when geometry
leaves it unoccluded and its rendered coverage passes the same 0.6 gate;
otherwise a qualifying sticker has an inferred, occluded center (1). Preview
markers are filled for visibility 2 and hollow for visibility 1. Sticker boxes
use clear support, extending to include the supervised center. Metadata records
both summed coverage and clear patch size, plus the center coverage and reason
for occlusion. Landmark boxes remain centered on their adjusted points.
The nine-class schema and `[1, 3]` keypoint shape are unchanged.

Label generation reuses mesh indices and per-sample cube membership, and
reuses the midpoint occlusion query already computed for motion diagnostics.
Remaining point-occlusion queries use posed meshes cached in BVHs and the same
quaternion animation curves as the renderer. Intersections on overlapping cube
bodies and colored shells are resolved in the original mesh coordinates; ambiguous
sticker boundaries use Blender's scene query. The cache is built once per
sample and released afterward. Point queries fall back to Blender for
independently animated/deforming or instanced geometry.

Each sample's `generation_timings` records scene setup, RGB rendering,
labeling, comparison previews, camera effects, and scene restoration. The
scene setup total includes randomization, placement and camera checks, and motion
setup. Secondary cube placement is timed within placement and camera checks.
The label total includes label setup (sticker geometry and render-pass
coverage when using Cryptomatte). The console also reports metadata writes and
memory cleanup (every eight samples) in the full sample total, plus dataset setup and
finalization times. `label_visibility_backend` records which path was used,
and `label_visibility_fallback_queries` counts ambiguous queries.
The default is `--label-visibility render`. `--label-visibility cached` uses
geometric start/mid/end masks, and `--label-visibility scene` forces Blender's
scene ray casts for debugging. `--label-raycasts` remains an alias. Legacy
multi-color stickers sharing one mesh fall back to geometric masks because
object Cryptomatte cannot distinguish their material slots.

Generate a matched comparison gallery (eight scenes, four variants per scene)
and labeled samples at the configured dataset resolution with:

```sh
blender model-support/synthetic-assets/cube.blend --background \
  --python model-support/render_blur_samples.py -- \
  --count 8 --backend METAL --output-dir model-support/runs/native-blur-samples
```

Use `CPU`, `CUDA`, or `OPTIX` in place of `METAL` as appropriate. Comparison
previews default to 320 pixels. The extra sharp/exposure/rolling renders are
only produced by this diagnostic script. It writes individual PNGs, comparison
contact sheets, label overlays, and motion metadata. Additional camera
degradation is disabled for these comparisons.

Run the Blender integration checks with:

```sh
blender --background --factory-startup --python-exit-code 1 \
  --python model-support/tests/blender_native_motion_blur.py
```

The browser's required ONNX artifacts, including the separate cube bounding-box
detector, are documented in [`../web/README.md`](../web/README.md).
Nothing in `experiment-records/` is used by this workflow.
