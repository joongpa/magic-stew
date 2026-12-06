"""Evaluate yolo26m-50k separately on metadata-tagged failure-pattern slices.

This is deliberately a post-render analysis step: it uses the pose model's
per-object ``boxes.conf`` threshold and never substitutes keypoint-presence
scores for detector confidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path


def metadata_value(meta: dict, field: str) -> str:
    if field == "scene":
        return str(meta.get("background", {}).get("failure_experiment_pattern", "unknown"))
    if field == "lighting":
        return str(meta.get("light", {}).get("failure_lighting_pattern", "unknown"))
    if field == "palette":
        return str(meta.get("sticker_materials", {}).get("failure_palette_pattern", "unknown"))
    if field == "camera":
        return str(meta.get("camera", {}).get("failure_camera_pattern", "unknown"))
    raise ValueError(field)


def make_slice_lists(dataset: Path, out: Path, fields: tuple[str, ...], require_pair_visible: bool) -> dict[str, int]:
    groups: dict[str, list[str]] = defaultdict(list)
    for metadata_path in sorted((dataset / "metadata").glob("*.json")):
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if require_pair_visible:
            direction = meta.get("background", {}).get("targeted_ambiguity_direction", {})
            required = {direction.get("true"), direction.get("toward_prediction")}
            if None in required or not all(
                any(
                    point.get("class") == color and point.get("visibility", 0) > 0
                    for point in meta.get("sticker_keypoints", {}).get("keypoints", [])
                )
                for color in required
            ):
                continue
        image = Path(str(meta["image"]))
        if not image.is_absolute():
            image = (Path.cwd() / image).resolve()
        if not image.is_file():
            continue
        key = "__".join(f"{field}_{metadata_value(meta, field)}" for field in fields)
        groups[key].append(str(image))
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for key, images in groups.items():
        path = out / f"{key}.txt"
        path.write_text("\n".join(images) + "\n", encoding="utf-8")
        counts[key] = len(images)
    return counts


def run_eval(args: argparse.Namespace) -> None:
    slice_dir = args.output / "slices"
    counts = make_slice_lists(args.dataset, slice_dir, tuple(args.fields), args.require_pair_visible)
    rows = []
    for key, count in sorted(counts.items()):
        if count < args.minimum:
            continue
        data_yaml = slice_dir / f"{key}.yaml"
        list_path = (slice_dir / f"{key}.txt").resolve()
        data_yaml.write_text(
            "\n".join(
                [
                    f"path: {args.dataset.resolve()}",
                    f"train: {list_path}",
                    f"val: {list_path}",
                    "kpt_shape: [1, 3]",
                    "names:",
                    "  0: corner",
                    "  1: corner-edge",
                    "  2: corner-edge-center",
                    "  3: white",
                    "  4: yellow",
                    "  5: orange",
                    "  6: red",
                    "  7: blue",
                    "  8: green",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        project = args.output / "evaluations" / key
        cmd = [
            args.python,
            str(args.sweep_script),
            "--model",
            str(args.model),
            "--data",
            str(data_yaml),
            "--dataset-root",
            str(args.dataset),
            "--thresholds",
            str(args.threshold),
            "--project",
            str(project),
            "--split",
            "val",
            "--imgsz",
            str(args.imgsz),
            "--batch",
            str(args.batch),
            "--workers",
            str(args.workers),
            "--skip-existing",
        ]
        subprocess.run(cmd, check=True)
        summary = project / "threshold_summary.json"
        result = json.loads(summary.read_text(encoding="utf-8"))
        run = result.get("runs", [{}])[0]
        rows.append({
            "slice": key,
            "samples": count,
            "precision_boxes": run.get("metrics", {}).get("metrics/precision(P)"),
            "recall_boxes": run.get("metrics", {}).get("metrics/recall(P)"),
            "map50_boxes": run.get("metrics", {}).get("metrics/mAP50(P)"),
            "map50_95_boxes": run.get("metrics", {}).get("metrics/mAP50-95(P)"),
            "background_false_positives": run.get("background_false_positives"),
        })
    with (args.output / "pattern_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["slice", "samples"])
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "slice_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sweep-script", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", default=".venv/bin/python")
    parser.add_argument("--fields", nargs="+", choices=("scene", "lighting", "palette", "camera"), default=("scene",))
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--minimum", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--require-pair-visible", action="store_true")
    run_eval(parser.parse_args())


if __name__ == "__main__":
    main()
