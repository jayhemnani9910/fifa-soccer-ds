# FIFA Soccer DS analytics

![The pipeline drawing boxes and track IDs on an amateur soccer match](docs/demo.gif)

Tracks soccer players in video and builds graphs of their movement, for sports analytics developers.

```bash
pip install git+https://github.com/jayhemnani9910/fifa-soccer-ds
```

[![CI](https://github.com/jayhemnani9910/fifa-soccer-ds/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/jayhemnani9910/fifa-soccer-ds/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

Project page: <https://jayhemnani9910.github.io/fifa-soccer-ds/>

It needs Python 3.12. The default install pulls the GPU build of PyTorch, and took 5.5 GB in a clean
container. On a bare Debian or Ubuntu system, OpenCV also needs `apt-get install libgl1 libglib2.0-0`.

## Usage

Cut a video into frames and run the pipeline. Frames have to be JPEGs named `frame_<number>.jpg`.

```bash
mkdir frames
ffmpeg -i match.mp4 -vf fps=10 -start_number 0 frames/frame_%06d.jpg
fifa-pipeline --frames-dir frames --output-dir outputs/run --weights yolov8n.pt --max-frames 0
```

`--max-frames` defaults to 30, and 0 means all of them. Use a new output directory for each run,
since files inside an existing one can be replaced.

You get this in the output directory:

```text
detections/              one JSON per frame
tracks/                  one JSON per frame, with track IDs, boxes and scores
overlays/                one image per frame, with the boxes drawn on
graphs/final_graph.json  graph metadata
pipeline_summary.json    counts and any failures
```

`pipeline_summary.json` also has `track_quality`: the most tracks in one frame, track IDs per that
number, the median frames per ID, and how many IDs were seen in one frame only. Many IDs per
on-screen track and short tracks mean the tracker is breaking identities.

Stop a run with Ctrl+C and it exits with 130 and marks the summary `"interrupted": true`, with
the counts for the frames it reached.

The demo above is a real run, using 12 seconds of an amateur match at 10 fps and the stock
`yolov8n.pt` at confidence 0.25. It gave 120 frames, 1728 detections, 62 track IDs, and a graph with
371 nodes and 990 edges. It took about 10 seconds on my laptop CPU (i7-11370H). That is one run, not
a benchmark.

Look at the 62 before trusting the tracks. No frame in that run had more than 20 tracks, so IDs
break and restart: `track_quality` shows 3.1 IDs per on-screen track and a median of 17 frames per
ID. An earlier version of this demo said 43 IDs. The tracker then reused freed IDs, which merged
different players under one number and hid the breaks. Stock YOLOv8 also boxes every person,
including referees and people on the sideline.

## Ball possession

Add `--possession` to track the ball and say which team has it, frame by frame. This follows a
recipe that is common in short demos:

1. `--wide-shots-only` keeps a frame only when at least half of it is grass and the median
   player box is under 12% of the frame height. Close-ups, replays and crowd shots are skipped
   and counted in `skipped_not_wide`.
2. The ball comes from `--ball-weights`, a dedicated one-class model (see below), or else from
   the main model's `sports ball` class.
3. A single-object ball tracker keeps the candidate nearest the last ball, within the distance
   it could have moved. Frames with no fitting candidate have no ball. Nothing is interpolated.
4. Teams come from two clusters of shirt colour (torso, grass left out, in Lab). Team 0 is the
   larger cluster, not the home side. Tracks far from both, mostly referees and keepers, get no
   team: they can block the ball but never own it.
5. The player nearest the ball, within 45 px at 720p (`--possession-radius`, scaled with frame
   height), is on the ball. A team gains possession after `--possession-hold-frames` on-ball
   frames (default 10) with no touch by the other side or a referee in between. Frames with
   nobody near the ball neither count nor break the run, and the last team keeps it. A frame
   without a ball, or before anyone has held it, is unknown and not split.

```bash
fifa-pipeline --frames-dir frames --output-dir outputs/possession --weights yolov8n.pt \
  --max-frames 0 --wide-shots-only --possession --ball-weights /path/to/ball.pt
```

`possession.json` has the per-frame ball box, team and player, the team of each track, and the
totals. Shares are of the frames where possession is known; `frames_unknown` says how many were
not. Overlays get team-coloured boxes, the ball's path and a possession board. Frames are
assumed consecutive: hold frames and ball speed limits mean nothing on frames seconds apart.

Why 10 frames and not 40 in a row: on 30 fps broadcast footage the ball is within reach of the
player who has it in only about a third of the frames, so 40 in a row never happened in 10 s of
one team keeping the ball.

Measured on two 10 s Clásico clips (wide shots, `yolov8n.pt` for players), with teams checked by
eye: of 81 outfield tracks none got the wrong team and 2 got none; of 9 referee and keeper tracks
7 got none and 2 joined a team. With the ball model below, possession was known in 77 of 290
frames of a held-out clip and 240 of 300 frames of a training-video clip, and in both it went to
the team that had the ball on screen. With stock `yolov8n.pt` the ball was found in 50 and 40
frames, and the held-out clip got no possession at all. That is two clips, not a benchmark.

Known limits: a referee or keeper can still join a team cluster, and tracker IDs can survive a
camera cut.

### Training a ball model

`fifa-train-ball` builds a one-class ball model without hand labels. A large COCO model labels
the ball on wide frames at 1920 px, and only boxes it scores at least 0.2 that sit on grass are
kept. Spot-checked by eye, about 9 in 10 of those are the ball. Its false balls are mostly
yellow things in the crowd, on boards and on feet, which the on-grass rule removes.

```bash
fifa-train-ball label --frames-dir frames --teacher yolo26x.pt --output labels.json
fifa-train-ball dataset --labels labels.json --output-dir ball_dataset
fifa-train-ball train --data ball_dataset/data.yaml --base yolo26s.pt
fifa-train-ball evaluate --labels heldout_labels.json --weights best.pt yolov8n.pt
```

Results from one run, on La Liga broadcast footage, measured against teacher boxes, not human
labels. Dataset: 1,707 training and 427 validation frames from one match video, split in frame
order. `yolo26s.pt` trained 40 epochs at 1280 px (about 1.5 h on an RTX 3070 Laptop) reached
mAP50 0.847 and mAP50-95 0.653 on validation. On 320 frames of a different match (held out,
ball counted when its centre is within 10 px):

| Model | Precision | Recall |
| --- | --- | --- |
| stock `yolov8n.pt`, `sports ball` | 0.75 | 0.31 |
| trained ball model | 0.72 | 0.62 |

The weights are not in this repo.

## How it works

```text
frame directory ─┐
local/live video ├─> YOLO/Ultralytics ─> ByteTrack-style tracker ─> track history
YouTube URL ─────┘             │                                  │
                              └─> detection JSON/overlays          ├─> spatial-temporal graph
                                                                 ├─> optional GNN inference
validated homography + classified teams ──────────────────────────└─> tactical aggregates

FastAPI batch service ─> bounded background task ─> pipeline orchestrator ─> isolated output dir
FastAPI live service  ─> RTSP capture + detector/tracker ─> current detections/health endpoints
```

| Command | What it does |
| --- | --- |
| `fifa-pipeline` | Frame directory or YouTube pipeline (`python -m src.pipeline_full`) |
| `fifa-detect` | Detection on one image or local video (`python -m src.detect.infer`) |
| `fifa-live` | Camera, file or explicitly allowed RTSP input (`python -m src.live.run_live`) |
| `fifa-train-ball` | Labels balls with a large teacher model, builds a one-class dataset, trains and scores a ball detector (`python -m src.detect.train_ball`) |
| `fifa-train-gnn` | Trains the position classifier that `--gnn-weights` loads, from a trusted PyG dataset with one label per node (`python -m src.models.train_gcn`) |
| `src.api.main:app` | Batch YouTube analysis API |
| `src.main:app` | Live stream control API |

## What it does not do

No model weights, datasets, homography calibration or trained GNN checkpoint are tracked in Git. It
is not a trained soccer model or a production service. Accuracy, throughput and GPU behavior on real
footage have not been measured, so check them with your own checkpoint and hardware.

Tracker IDs are not player identities. It does not infer events, passes, touches, PPDA or
named-player stats. Possession is attributed by distance to the ball, not from touches.

| Area | State | Limit |
| --- | --- | --- |
| Frames to detection, tracking and graph | Implemented, tested with synthetic data and model doubles | Needs a compatible, trusted YOLO checkpoint and real frames |
| Image and video detection CLI | Implemented | Not benchmarked |
| Batch YouTube API | Implemented, with bounded tasks, strict URL checks, download limits and cleanup | Needs network, yt-dlp, FFmpeg and a checkpoint |
| Live file, camera and RTSP | Implemented | No WebRTC or HLS re-streaming. Real RTSP and GPU runs not tested in the audit |
| Tactical pitch control | Implemented behind a flag | Needs a validated homography file and a successful two-team classification |
| Ball tracking and possession | Implemented behind `--possession`, in the CLI, batch API and live services | Shares rest on jersey-colour teams and teacher-labelled ball training; no hand-labelled ground truth |
| GraphSAGE/GCN training and inference | Implemented, unit tested | No trained checkpoint or labeled graph dataset shipped |
| ONNX export | Implemented, with structural checks and an ONNX Runtime load check | Needs a compatible checkpoint. TensorRT needs NVIDIA tooling |
| MLflow and DVC | MLflow is optional. The DVC stage is kept | DVC is not installed by default, see below. No remote configured |
| Weekly retraining | Library code that refuses to run without real loaders and an evaluator | No scheduler or data loader launcher. The default fine-tune trainer does not update weights |
| LoRA fine-tuning (`src/detect`) | Scaffold | Not functional against real Ultralytics |

[AUDIT_REPORT.md](AUDIT_REPORT.md) and [DEPENDENCY_UPGRADE_REPORT.md](DEPENDENCY_UPGRADE_REPORT.md)
hold the evidence and the remaining risks from the July 2026 audit.

## Install details

Linux is what CI and the containers run. Python 3.11 is not supported. FFmpeg is needed for video
and audio work. The CUDA container needs Docker with a compatible NVIDIA runtime.

To work on the code, follow [CONTRIBUTING.md](CONTRIBUTING.md). The optional extras are `audio`,
`data`, `dev`, `export` and `mlops`:

```bash
python -m pip install -e ".[audio,data,dev,export,mlops]"
```

`pyproject.toml` is the source of truth for dependencies, and `requirements.txt` only wraps an
editable dev install. PyTorch, CUDA and ONNX Runtime versions are tied together, so don't upgrade one
alone.

## Models and data

Before a real run:

1. Bring a YOLO checkpoint you trust, with known provenance and license.
2. Bring frames or video you have the right to process.
3. Set `--gnn-weights` only if you have a compatible trained position classifier.
4. Enable tactical analytics only with `--calibration-path` pointing at a validated calibration.

```bash
fifa-pipeline \
  --frames-dir frames \
  --output-dir outputs/calibrated_run \
  --weights /path/to/trusted-yolo.pt \
  --enable-tactical-analytics \
  --calibration-path /path/to/calibration.json
```

The calibration fits every frame by default (`--calibration-mode static`), which is right only for
a fixed camera. For a broadcast camera that pans and zooms, calibrate the first frame and pass
`--calibration-mode track`. Each frame is then matched to the first on pitch texture, with the
detected players masked out. A camera cut, or a frame that cannot be matched, ends tracking: that
frame and every later one are skipped in the tactical output and counted in
`uncalibrated_frames_skipped`. `tactical/calibration_track.json` lists each frame's status and
matrix.

How well it follows the camera, measured on one 50-frame ESPN highlights shot of a zooming pan
with the first frame calibrated by hand: at the last frame, five hand-marked pitch points are off
by 1.65 m on average (static: 11.2 m). The error is uneven. Points on the far side are within
about 1 m, but the penalty box corner nearest the camera is 4.3 m off, because the near grass has
few features to track. The cut that follows the shot was caught. It runs at about 23 ms a frame on
CPU. The painted lines are not used to correct drift: two ways of snapping to them were tried and
both made this shot worse.

PyTorch and PyG files can hold executable pickle payloads. The GNN training CLI therefore requires
`--trust-pickled-dataset`, so use it only on data you made or checked. Ultralytics restricted
checkpoint loading is on by default.

Container runs read the ignored `models/` directory at `/app/models`. Put a reviewed checkpoint at
`models/yolov8n.pt`, or set `APP_YOLO_WEIGHTS` to another mounted path. The host-side `YOLO_WEIGHTS`
setting is separate.

## API

```bash
make run
```

This starts on `127.0.0.1:8000`, with OpenAPI docs at `/docs`. `/ready` returns 503 until
`YOLO_WEIGHTS` points at a checkpoint.

The batch API covers health and readiness, analysis tasks (submit, status, cancel), pipeline info,
system and task metrics as JSON, and tactical results. The live API in `src.main:app` covers stream
start and stop, current detections, checkpoint metadata and health.

For possession, send `"possession": true` (and optionally `"wide_shots_only": true`) to the
batch `/analyze`. It needs `frame_rate` of at least 5; hold frames are a third of a second. The result
has a `possession` block. On the live API, start a stream with `"possession": true` and read
`GET /possession`: the totals so far, who has the ball now, and `teams_ready`, which stays false
until jersey colours from the first 50 frames are clustered. Set `"possession_hold_frames"` from
the stream's frame rate (default 10, for about 30 fps). Both services take a dedicated ball model from
`BALL_WEIGHTS`; when it is set it must be a readable file. `fifa-live --possession` does the same
on a camera or file, with the board drawn on the preview.

Config comes from process environment variables only. There is no dotenv loader, so editing `.env`
does nothing for `make run`. Export the values in your shell, or use the `dev` Compose profile
(`docker compose --profile dev up dev`), the one service that reads `.env`. See
[.env.example](.env.example) for the list.

For anything not on loopback, set both of these. Both APIs check them, and clients then send
`X-API-Key`. Only `/health` (and `/`, `/ready` on the batch API) and the docs pages stay open.

```bash
export API_REQUIRE_KEY=true
export API_KEY='generate-a-long-random-secret-outside-the-repository'
```

`API_KEY` can hold several keys separated by commas, one per client. On the batch API each key sees
and cancels only the tasks it created, and gets its own rate limit. Without keys, limits count per
client address.

Set `CORS_ALLOWED_ORIGINS` explicitly, and leave private RTSP addresses off unless you have a narrow
allowlist. CORS is not authentication. The task store lives in one process and is bounded, so it
won't work for durable multi-worker jobs.

## YouTube and live source limits

- The batch workflow only accepts explicit HTTPS YouTube video hosts and IDs.
- Download size and duration are capped by config.
- A task analyses `frame_rate` frames per second (default 1) from the start of the video, up to
  `processing.max_frames` (300), so tracks follow consecutive frames.
- Public live APIs reject private and link-local RTSP targets unless you allow them.
- Output names stay under `ANALYSIS_OUTPUT_ROOT`.
- Media and model provenance, retention, privacy and licensing are up to you.

## DVC, MLflow and containers

`dvc.yaml` defines one `analyze_frames` stage from `params.yaml`. It fails on purpose when the frames
or weights are missing. There is no sample-data stage and no DVC remote. `make setup-all` does not
install the DVC CLI, because DVC 3.67.1 pulls DiskCache 5.6.3, whose default pickle deserialization
had an unfixed advisory at the time of the audit. Run DVC in its own environment once that is fixed
or you accept the risk.

MLflow is optional and a tracking failure won't stop a run. Set `MLFLOW_REQUIRED=true` if it should.

Compose exposes the app and the optional MLflow service on loopback only, with read-only, non-root
runtime settings, and has `dev` and `mlops` profiles:

```bash
docker compose config
docker compose up --build app
APP_BUILD_TARGET=mlops APP_MLFLOW_TRACKING_URI=http://mlflow:5000 \
  docker compose --profile mlops up --build app mlflow
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build app
```

The last line is the NVIDIA GPU override. It needs the NVIDIA Container Toolkit and a driver that
matches the pinned CUDA image. The base Compose file does not ask for a GPU.

## Layout

```text
src/api/         batch FastAPI app and task lifecycle
src/analytics/   team classification and calibrated tactical calculations
src/calib/       homography and pixel-to-pitch transforms
src/data/        data loading helpers
src/detect/      Ultralytics inference, ONNX/TensorRT export, LoRA scaffold
src/graph/       spatial-temporal graphs and position classifier
src/live/        capture, overlay and live processing
src/models/      GraphSAGE dataset and training
src/track/       tracker runtime and detection-to-track pipeline
src/youtube/     bounded download, metadata and media helpers
tests/           unit, API, integration-style, security and smoke tests
scripts/         data and test video utilities
```

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md). Report vulnerabilities through [SECURITY.md](SECURITY.md),
not a public issue.

## License and credits

Copyright (C) 2026 Jay Hemnani. The code is licensed under the [GNU AGPL v3.0](LICENSE), because it
depends on [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. The license
gives no rights to third-party footage, datasets, model weights or logos.

`docs/demo.gif` is CC BY-SA 4.0, not AGPL. It is made from
[a clip of ACBB v. Olympique Adamois](https://commons.wikimedia.org/wiki/File:ACBB_v._Olympique_Adamois_(R%C3%A9gional_2_-_Ligue_Paris-Ile-de-France)_-_12%C3%A8me_journ%C3%A9e_-_Stade_Alphonse_Le_Gallo_(Boulogne-Billancourt,_FR92)_-_11-02-2024_85.webm)
by Manchesterunited1234, trimmed and scaled, with the pipeline's boxes drawn on and terminal cards
added.
