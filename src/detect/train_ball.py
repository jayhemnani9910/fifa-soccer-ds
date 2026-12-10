"""Train a dedicated ball detector from match frames.

The stock COCO model misses most broadcast balls: on a wide shot the ball is a few pixels
across. This module builds a one-class training set and fine-tunes a YOLO model on it.

There are no hand labels. A large teacher model, run at high resolution, labels the ball on
wide shots, and only its confident boxes become labels. The numbers this reports are
measured against those teacher labels on held-out frames, not against human ground truth,
and every report says so.

    fifa-train-ball label   --frames-dir DIR --teacher yolo26x.pt --output labels.json
    fifa-train-ball dataset --labels labels.json --output-dir build/ball/dataset
    fifa-train-ball train   --data build/ball/dataset/data.yaml --base yolo26s.pt
    fifa-train-ball evaluate --labels test_labels.json --weights best.pt yolov8n.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.detect.shot_filter import GRASS_HSV_HIGH, GRASS_HSV_LOW, WideShotFilter
from src.track.ball import ball_class_names

LOGGER = logging.getLogger(__name__)

COCO_PERSON = 0
COCO_SPORTS_BALL = 32
FRAME_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True, slots=True)
class Match:
    """Detections matched to label boxes by centre distance."""

    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> float | None:
        found = self.true_positives + self.false_positives
        return self.true_positives / found if found else None

    @property
    def recall(self) -> float | None:
        expected = self.true_positives + self.false_negatives
        return self.true_positives / expected if expected else None


def _frame_files(frames_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in frames_dir.iterdir()
        if path.suffix.lower() in FRAME_SUFFIXES and path.is_file() and not path.is_symlink()
    )


def _boxes(result: Any, class_id: int) -> list[dict[str, Any]]:
    boxes = []
    for xyxy, cls, conf in zip(
        result.boxes.xyxy.tolist(),
        result.boxes.cls.tolist(),
        result.boxes.conf.tolist(),
        strict=True,
    ):
        if int(cls) == class_id:
            boxes.append({"bbox": [round(v, 2) for v in xyxy], "score": round(float(conf), 4)})
    return boxes


def label_frames(
    frames_dir: Path,
    teacher: Any,
    imgsz: int = 1920,
    min_score: float = 0.05,
    shot_filter: WideShotFilter | None = None,
) -> list[dict[str, Any]]:
    """Run the teacher on every frame and keep its ball candidates for wide shots."""
    import cv2

    shot_filter = shot_filter or WideShotFilter()
    records: list[dict[str, Any]] = []
    files = _frame_files(frames_dir)
    for index, path in enumerate(files):
        image = cv2.imread(path.as_posix())
        if image is None:
            LOGGER.warning("Skipping unreadable frame %s", path)
            continue
        result = teacher.predict(
            image,
            imgsz=imgsz,
            conf=min_score,
            classes=[COCO_PERSON, COCO_SPORTS_BALL],
            verbose=False,
        )[0]
        players = _boxes(result, COCO_PERSON)
        shot = shot_filter.check(
            image, [player["bbox"] for player in players if player["score"] >= 0.25]
        )
        balls = sorted(_boxes(result, COCO_SPORTS_BALL), key=lambda box: -box["score"])
        records.append(
            {
                "path": path.resolve().as_posix(),
                "width": image.shape[1],
                "height": image.shape[0],
                "wide": shot.is_wide,
                "shot_reason": shot.reason,
                "balls": balls if shot.is_wide else [],
            }
        )
        if (index + 1) % 250 == 0:
            LOGGER.info("Labelled %d/%d frames", index + 1, len(files))
    return records


def grass_around(image: np.ndarray, bbox: list[float]) -> float:
    """Share of grass in a ring two box-sizes around a box, the box itself left out.

    The teacher's false balls are mostly bright yellow things in the crowd, on boards or on
    feet; a ball in play is nearly always surrounded by pitch.
    """
    import cv2

    x1, y1, x2, y2 = bbox
    width, height = max(x2 - x1, 8.0), max(y2 - y1, 8.0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top = int(max(0, cx - 2 * width)), int(max(0, cy - 2 * height))
    right = int(min(image.shape[1], cx + 2 * width))
    bottom = int(min(image.shape[0], cy + 2 * height))
    if right <= left or bottom <= top:
        return 0.0
    hsv = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, GRASS_HSV_LOW, GRASS_HSV_HIGH) > 0
    inside = np.zeros_like(grass)
    inside[
        max(0, int(y1) - top) : max(0, int(y2) - top),
        max(0, int(x1) - left) : max(0, int(x2) - left),
    ] = True
    ring = ~inside
    return float(grass[ring].sum()) / max(1, int(ring.sum()))


def confident_labels(
    records: list[dict[str, Any]], min_score: float = 0.2, min_grass: float = 0.6
) -> list[dict[str, Any]]:
    """Wide frames whose best teacher ball is confident and sits on the pitch.

    Spot-checked on the Clasico frames: about 9 in 10 of these are the ball. Frames without
    such a ball are left out, not kept as negatives: the teacher misses balls, and a missed
    ball kept as background would teach the model to miss it too.
    """
    import cv2

    if not 0 < min_score <= 1 or not 0 <= min_grass <= 1:
        raise ValueError("min_score must be in (0, 1] and min_grass in [0, 1]")
    kept = []
    for record in records:
        if not (record["wide"] and record["balls"]) or record["balls"][0]["score"] < min_score:
            continue
        image = cv2.imread(record["path"])
        if image is not None and grass_around(image, record["balls"][0]["bbox"]) >= min_grass:
            kept.append(record)
    return kept


def build_dataset(
    records: list[dict[str, Any]],
    output_dir: Path,
    min_score: float = 0.2,
    min_grass: float = 0.6,
    val_fraction: float = 0.2,
) -> dict[str, int]:
    """Write a one-class YOLO dataset from the teacher's confident on-pitch balls.

    The validation split is the last ``val_fraction`` of the frames in order, not a random
    sample, so neighbouring frames of one moment do not land on both sides.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Dataset directory is not empty: {output_dir}")

    usable = confident_labels(records, min_score, min_grass)
    if len(usable) < 10:
        raise ValueError(f"Only {len(usable)} frames have a confident ball; need at least 10")
    split_at = int(len(usable) * (1 - val_fraction))
    counts: dict[str, int] = {}
    for split, chunk in (("train", usable[:split_at]), ("val", usable[split_at:])):
        images = output_dir / "images" / split
        labels = output_dir / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for record in chunk:
            source = Path(record["path"])
            # Names repeat across frame folders, so prefix the folder name.
            name = f"{source.parent.name}__{source.stem}"
            (images / f"{name}{source.suffix}").symlink_to(source)
            x1, y1, x2, y2 = record["balls"][0]["bbox"]
            width, height = record["width"], record["height"]
            (labels / f"{name}.txt").write_text(
                f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n",
                encoding="utf-8",
            )
        counts[split] = len(chunk)

    (output_dir / "data.yaml").write_text(
        f"path: {output_dir.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\nnames:\n  0: ball\n",
        encoding="utf-8",
    )
    return counts


def match_balls(
    predicted: list[list[float]], expected: list[list[float]], max_distance: float = 10.0
) -> Match:
    """Greedy one-to-one match of ball boxes by centre distance, closest pairs first.

    IoU is a poor test for a ball a few pixels wide: one pixel of offset halves it. A centre
    within ``max_distance`` pixels counts as the same ball.
    """

    def centre(box: list[float]) -> tuple[float, float]:
        return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

    pairs = sorted(
        (math.dist(centre(p), centre(e)), i, j)
        for i, p in enumerate(predicted)
        for j, e in enumerate(expected)
    )
    used_predicted: set[int] = set()
    used_expected: set[int] = set()
    for distance, i, j in pairs:
        if distance > max_distance:
            break
        if i in used_predicted or j in used_expected:
            continue
        used_predicted.add(i)
        used_expected.add(j)
    return Match(
        true_positives=len(used_predicted),
        false_positives=len(predicted) - len(used_predicted),
        false_negatives=len(expected) - len(used_expected),
    )


def evaluate(
    labelled: list[dict[str, Any]],
    model: Any,
    ball_class: int,
    conf: float,
    imgsz: int | None = None,
) -> dict[str, Any]:
    """Score a model's best ball per frame against teacher labels (see confident_labels).

    Only labelled frames are scored; frames where the teacher found no confident ball are
    not, since nobody knows whether a ball was there. ``imgsz`` None runs the model at its
    own default size, which is how the pipeline runs it.
    """
    import cv2

    total = Match(0, 0, 0)
    frames = 0
    for record in labelled:
        image = cv2.imread(record["path"])
        if image is None:
            continue
        options = {"conf": conf, "verbose": False} | ({"imgsz": imgsz} if imgsz else {})
        result = model.predict(image, **options)[0]
        found = sorted(_boxes(result, ball_class), key=lambda box: -box["score"])[:1]
        match = match_balls([b["bbox"] for b in found], [record["balls"][0]["bbox"]])
        total = Match(
            total.true_positives + match.true_positives,
            total.false_positives + match.false_positives,
            total.false_negatives + match.false_negatives,
        )
        frames += 1
    return {
        "frames_scored": frames,
        "true_positives": total.true_positives,
        "false_positives": total.false_positives,
        "false_negatives": total.false_negatives,
        "precision": None if total.precision is None else round(total.precision, 4),
        "recall": None if total.recall is None else round(total.recall, 4),
        "labels": "teacher model boxes, not human ground truth",
    }


def _ball_class(model: Any) -> int:
    allowed = ball_class_names(model)
    return next(int(k) for k, v in model.names.items() if str(v) in allowed)


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI entrypoint
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train a dedicated ball detector")
    commands = parser.add_subparsers(dest="command", required=True)

    label = commands.add_parser("label", help="Label balls on wide frames with a teacher model")
    label.add_argument("--frames-dir", type=Path, required=True)
    label.add_argument("--teacher", required=True, help="Large COCO YOLO weights")
    label.add_argument("--output", type=Path, required=True)
    label.add_argument("--imgsz", type=int, default=1920)

    dataset = commands.add_parser("dataset", help="Build a YOLO dataset from label files")
    dataset.add_argument("--labels", type=Path, nargs="+", required=True)
    dataset.add_argument("--output-dir", type=Path, required=True)
    dataset.add_argument("--min-score", type=float, default=0.2)
    dataset.add_argument("--min-grass", type=float, default=0.6)
    dataset.add_argument("--val-fraction", type=float, default=0.2)

    train = commands.add_parser("train", help="Fine-tune a YOLO model on the ball dataset")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--base", required=True, help="Starting weights, e.g. yolo26s.pt")
    train.add_argument("--project", type=Path, default=Path("build/ball/runs"))
    train.add_argument("--imgsz", type=int, default=1280)
    train.add_argument("--epochs", type=int, default=60)
    train.add_argument("--batch", type=int, default=8)

    score = commands.add_parser("evaluate", help="Score models against teacher labels")
    score.add_argument("--labels", type=Path, required=True)
    score.add_argument("--weights", nargs="+", required=True)
    score.add_argument("--imgsz", type=int, default=None, help="Default: each model's own")
    score.add_argument("--conf", type=float, default=0.25)
    score.add_argument("--output", type=Path)

    args = parser.parse_args(argv)
    from ultralytics import YOLO

    if args.command == "label":
        records = label_frames(args.frames_dir, YOLO(args.teacher), imgsz=args.imgsz)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"teacher": args.teacher, "imgsz": args.imgsz, "frames": records}),
            encoding="utf-8",
        )
        wide = sum(r["wide"] for r in records)
        with_ball = sum(bool(r["balls"]) for r in records)
        LOGGER.info("%d frames, %d wide, %d with a ball candidate", len(records), wide, with_ball)
    elif args.command == "dataset":
        records = []
        for path in args.labels:
            records.extend(json.loads(path.read_text(encoding="utf-8"))["frames"])
        counts = build_dataset(
            records, args.output_dir, args.min_score, args.min_grass, args.val_fraction
        )
        LOGGER.info("Dataset written to %s: %s", args.output_dir, counts)
    elif args.command == "train":
        model = YOLO(args.base)
        model.train(
            data=args.data.resolve().as_posix(),
            imgsz=args.imgsz,
            epochs=args.epochs,
            batch=args.batch,
            project=args.project.resolve().as_posix(),
            name="ball",
            # Flips are fine; mosaic and scale changes keep the tiny ball in view.
            fliplr=0.5,
        )
    else:
        labelled = confident_labels(json.loads(args.labels.read_text(encoding="utf-8"))["frames"])
        report = {}
        for weights in args.weights:
            model = YOLO(weights)
            report[weights] = evaluate(labelled, model, _ball_class(model), args.conf, args.imgsz)
            LOGGER.info("%s: %s", weights, report[weights])
        if args.output:
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover
    main()
