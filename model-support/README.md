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

Rendering and label times are printed separately and stored in each sample's
`generation_timings` metadata. `label_visibility_backend` records which path
was used, and `label_visibility_fallback_queries` counts ambiguous queries.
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
