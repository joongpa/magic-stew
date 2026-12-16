# Magic Stew web detector

Svelte, TypeScript, and Vite application for cube recognition and solve
reconstruction. ONNX inference runs locally in WebGPU workers, with pose fitting
and move search provided by the Rust/WASM code in `../pose-fitter/`.

Everything in `../experiment-records/` is unused historical material. The app,
its build, and its tests do not use that directory or its Python package.

## Run

From the repository root, with Node 22.3 or newer:

```sh
cd web
npm ci
npm run dev
```

Open the printed localhost URL in a browser with WebGPU support. Image and video
uploads use the detector at `/`; camera solves use the cube timer at `/timer`.
Detector inference requires a WebGPU adapter inside the browser worker.
If initialization fails, the app shows the failing step. CPU inference is disabled
on the site.
Use **Crop image** or **Crop video** to select the area sent to the detector.
From review, use **Crop video** to revise the crop while keeping the selected
time range. Applying a crop returns to solve setup and clears the detections
and fits from the previous crop. During reconstruction, cancel to return to
setup and edit the crop.

The current uploaded video, trim, crop, and scramble are stored in this
browser. Refresh reopens solve setup. Use **Clear** to remove the saved video.

The app prepares a lower-resolution preview locally when opening a video.
Trim handles scrub through these cached frames. Typed trim times can preview
the original frame, and reconstruction uses the original video.

Uploaded-video reconstruction shows a progress bar, percentage, and elapsed
time beneath the footage.

**Video without a scramble (experimental).** Leave **Initial scramble** blank.
Include a stationary view of the scrambled cube before the first turn and a
clear solved cube at the end. Keep the cube visible through the solve. The
first half of the bar tracks fitting. The second half tracks a bounded search
from the solved end back to the opening. Review the moves against the video,
especially during occlusions and fast turns. Several paths can fit the same
visible stickers. **Inferred starting state** gives an equivalent setup for
replay. The original scramble may differ. If either boundary is missing, adjust
the trim or enter the scramble. Camera and timer behavior is unchanged.

**Video with a scramble.** The bar tracks the furthest frame where a search
candidate has usable sticker evidence and at most one wrong color. The forward
search starts as fitted frames arrive. The backward search starts after the
video pass if reconstruction still needs it. If progress stays at the same
point for 20 seconds, reconstruction stops and opens the available partial
result in review.
Camera access requires browser permission and HTTPS or localhost. Hold space
for 0.3 seconds and release to start a solve; any newly pressed key stops it.

## Cube Pose Labeler

Open `/pose-labeler/` on the local dev server to trim solve videos, draft pose
annotations, and review sampled frames. See the [real footage labeling
guide](../model-support/README.md#label-real-solve-footage) for shortcuts and
training export.

## Detector Lab

Open `/detector-lab/` on the same localhost server and load a local video.
Scrub to a representative frame and use **Crop video** to select the area
for both detectors. Select **Start analysis** to process the clip using
that crop or using the full frame if you skip cropping.
The separate viewer uses the main app's detector manifest, inference worker,
video decoder, and sequential ROI tracking. It plays a silent preview and runs
detection in the background so you can scrub while analysis progresses.
Pinch on a trackpad or use the **Zoom** slider. Scroll in either direction
over the zoomed video or drag to pan, and select **Fit** to reset. Markers
stay the same on-screen size. Hover a landmark to see the model scores for all three
landmark classes and the separate keypoint-presence score.

Switch between **Class-aware NMS**, **Grouped stickers**, and **Raw stickers** on
the displayed frame. A sticker must pass the same 0.90 pose object/class
score gate and separate keypoint-presence floor to appear. In grouped mode,
nearby proposals below 0.90 can still contribute evidence if their boxes and
keypoints match an admitted sticker and they meet the presence floor.
Grouping takes the peak score per color across those proposals. The inspector
reports these scores and their normalized weights. The weights are relative evidence, not calibrated
probabilities. Landmark suppression and ROI tracking use the main app's
baseline detections in every mode.

The main app uses **Grouped stickers** for display, pose fitting, and move
search. The fitter receives one point per group and move search uses the
weights from those same groups. A weight of at least 5% supports keeping a
sticker's expected color. A candidate move that changes it gets support at 30%
or higher. These thresholds score individual stickers. Search still ranks
whole states using all assigned stickers and pose geometry. The sticker
admission gate remains 0.90 by default.

## Export a solve video

After a full reconstruction of an uploaded video, choose **Export video**.
Preview either vertical (1080 × 1920) or horizontal (1920 × 1080) output. Both
layouts give the footage a separate area from the reconstructed cube,
highlighted moves, and the Gaussian TPS chart. Automatic framing uses a
fixed crop covering the cube's detected motion across the selected range; it
applies that same crop before, during, and after the solve and scales it to
fill the footage panel. It keeps the full source frame when the crop would
cut off the cube. **Show the whole frame** is also available.

The preview has its own play/pause button and timeline below the picture, so
it can be played and scrubbed independently of the main display. Preview audio
plays with the footage.

Exports play the entire original video once at full speed and always include
the original audio when present. The preview timeline covers the full video
too. Selecting a solve range only limits reconstruction; it does not trim the
export or shift the solve's source timestamps. The cube renders at 60 fps using the same
legal-layer easing and current orientation as the projected cube viewer;
rotate that viewer to choose the exported view. Source footage stays at up to
30 fps. Raw detections are not shown. The cube, move list, and TPS panels remain
visible throughout the clip, including the lead-in and post-solve footage.

Export runs locally and can be canceled. The download uses MP4 when the browser
can encode H.264 and the required audio, with WebM as a fallback. Original
duration and source timestamps are retained. This export currently uses
uploaded videos; it does not export archived camera timer sessions.

The browser check at `/tests/video-export.html` generates a synthetic clip and
verifies portrait/landscape encoding, audio, 60 fps timestamps, and cancellation.

## Required model files

Model weights are not committed. Place the ONNX files described by
`public/models/detector.json` under `public/models/` before running inference.
The application uses only these two models:

| Stage | File | Contract |
| --- | --- | --- |
| Cube bounding box | `cube-bbox-640.onnx` | One cube class; dynamic rectangular input; output `[1, 5, N]` |
| Pose | `cube-pose-256.onnx` | Fixed 256 × 256 input; nine classes; one keypoint per object; output `[1, 16, 1344]` |

Production builds include only the 256px pose model and the cube detector,
even if other model resolutions exist locally. Use FP32, batch-one models with
embedded NMS disabled. The retained pose training and Blender generator live in
[`../model-support/`](../model-support/README.md).
Keep the source filenames in `public/models/`; production builds fingerprint
the model filenames in `dist/` and update the deployed manifest automatically.

Pose class scores use thresholds of 0.25/0.40/0.25 for the three landmarks and
0.90 for the six sticker colors. Keypoint-presence scores are separate channels;
they are not per-point localization confidence. The cube bounding-box detector
also has its own score and threshold. `detector.json` specifies the full tensor
layout, thresholds, tracking settings, and model provenance.

## Required WASM artifacts

Build the Rust and OpenCV camera kernels using
[`../pose-fitter/README.md`](../pose-fitter/README.md).
`npm run sync:runtime` copies the generated artifacts and ONNX Runtime bootstrap
into `public/pose/` and `public/runtime/`. It runs automatically before `dev`
and `build`. These generated directories are ignored by Git.

## Browser caching

Production builds cache the app shell and current WASM runtime for offline use.
Model weights download only after a WebGPU adapter is available, then enter the
browser cache on first use. App/runtime files can still cache on unsupported
browsers. Content-based versions let UI updates reuse unchanged weights.
Old generated WASM files are omitted from the deployment.

Updates install in the background and apply after all app tabs close. The app
and previously loaded model versions can reopen offline while their files remain
cached. New model versions, cleared site data, browser eviction, or private
browsing can require another download. Caching is disabled in the Vite dev server;
use `npm run build` and `npm run preview` to test it. The supplied `_headers` file
adds HTTP cache/isolation headers on hosts that support it; offline caching also
works without custom hosting headers.

## Validate and build

For GitHub Pages in the main `magic-stew` repository, run from the repository root:

```sh
npm --prefix web run build:pages
```

This rebuilds the generated top-level `docs/` folder for `/magic-stew/`, including
both required models, WASM, `.nojekyll`, and a direct `/timer/` entry page. Commit
`docs/` with source changes, then select **main → /docs** in GitHub Pages settings.
The hosting repository must be public on GitHub Free; private repositories
require an eligible paid plan. No separate deployment repository is needed.

To preview that exact build locally, run `npm --prefix web run preview:pages`
and open `http://localhost:4173/magic-stew/`. The Pages build replaces all of
`docs/`; keep source files in `web/`. A normal `build` still uses `web/dist/`.

From `web/`:

```sh
npm run check
npm test
npm run build
npm run preview
```

Tests cover detection and preprocessing, frame/camera timing, ROI tracking,
pose fitting, move search, reconstruction, recording, and timer replay. The
runtime and search tests use the checked-in fixtures in `src/lib/fixtures/` and
`../pose-fitter/tests/fixtures/`.

Serve `dist/` on static HTTPS hosting, including the generated model and runtime
files. Serve WASM as `application/wasm`. Cross-origin isolation headers are
configured for Vite development and preview:

```text
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

## Developer tools

- `scripts/local-diagnostics.ts`: local diagnostic capture storage for Vite.
- `scripts/profile-live-pipeline.mts`: profile a saved browser recording.
- `scripts/benchmark-search-memory.mjs`: compare WASM search memory behavior.
- `tests/`: browser-only checks for capture, frame presentation, and GPU processing.
- `tools/check-cube-motion.mts`: cube motion checks.

The former detailed experimental guide is preserved in
`../experiment-records/web/README.md` as an unused record.
