# Football Tactical Tracking HUD

A computer-vision pipeline for football footage combining hosted player/ball detection, persistent tracking, kit-colour grouping, pitch-plane projection, defensive-shape measurements, and a broadcast-style overlay.

## Technical Report / Slide Deck

[Automated Football Tactical Tracking — Technical Slide Deck](docs/Automated_Football_Tactical_Tracking.pdf)

9-slide engineering portfolio deck covering the 5-stage broadcast CV pipeline, HSV team-locking, homography caching, EMA smoothing, benchmarking, and visual validation.

## Pipeline

Video frames → Roboflow player/ball inference → Supervision ByteTrack → HSV kit classification + per-track majority vote → pitch keypoints → homography → pitch coordinates → smoothed metrics → HUD video.

## Models

- Player / ball: football-players-detection-3zvbc/11
- Pitch keypoints: football-field-detection-f07vi/14

Hosted inference uses inference-sdk at https://detect.roboflow.com. Set ROBOFLOW_API_KEY in your environment; never commit credentials.

## Setup

Python 3.13+ is the intended environment.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Windows PowerShell activation: .venv\Scripts\Activate.ps1

## Input videos

Place your input footage in the `assets/` directory before running the examples below. The repository currently includes the two visualisation images, but not the source MP4 files.

Expected video paths:
- `assets/ramsey_tracked.mp4`
- `assets/auba_tracked.mp4`

## Run

    python src/tracking_pipeline.py --input assets/ramsey_tracked.mp4 --output outputs/ramsey_hud.mp4 --kit-mode dark_vs_white

For the red-vs-blue footage:

    python src/tracking_pipeline.py --input assets/auba_tracked.mp4 --output outputs/auba_hud.mp4 --kit-mode red_vs_blue

Supported kit modes: dark_vs_white and red_vs_blue. HSV thresholds are heuristics and should be tuned for the actual footage.

## Design and engineering decisions

- Hosted inference avoids depending on a local model runtime. safe_infer retries transient server errors (including HTTP 5xx / 520) with bounded backoff.
- Upper-torso HSV sampling masks green grass. A rolling 30-frame majority vote per tracker ID reduces kit-label flicker and goalkeeper/referee contamination.
- Pitch inference runs every second frame by default. Keypoint confidence and array lengths are checked before homography estimation; the last valid transform is reused between updates.
- EMA smoothing reduces noise in line-height, back-line-width, and ball-speed estimates. Implausible speed spikes are rejected.
- ByteTrack IDs are temporary track identifiers, not player identities.

## Demo assets

### Dark vs white kits

![Dark vs white example](assets/ramsey_v2_grid.jpg)

### Red vs blue kits

![Red vs blue example](assets/auba_v2_grid.jpg)

## Limitations

HSV grouping is sensitive to lighting and similar kits. Track IDs may change after occlusion or cuts. A single homography assumes a planar pitch and stable camera view; camera cuts and zooms can invalidate it. Metric accuracy depends on keypoint ordering, calibration, frame timing, and tracking continuity. The tactical network is a proximity visualisation, not a pass prediction model.

## Future work

- Player re-identification and verified scorer/name tags
- Voronoi pitch-control and space-occupation maps
- 2D minimap with team shape and ball position
- Camera-cut detection and automatic homography invalidation
- Better kit segmentation and uncertainty reporting

See notebooks/README.md for a Google Colab workflow.
