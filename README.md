# Eufy Video Analysis

Review recorded video locally through motion metrics, continuity checks and owner annotations. The input is a folder of finalized MKV segments from an authorized camera. The analysis can describe motion and timestamp gaps. It is not designed for diagnosis or emergency monitoring.

## Install and run

Use Linux with Python 3.12 or newer, FFmpeg and FFprobe. Create a virtual environment and install `requirements.txt`. OpenCV and MediaPipe may require system libraries such as libGL and PortAudio.

Set `EUFY_ANALYSIS_ROOT` to a private state directory and `EUFY_VIDEO_DIR` to your prepared video directory. Both paths must be outside Git. Copy `examples/analysis-config.example.json` to `analysis-config.json` in the state directory, assign mode `0600` and set cutoffs appropriate to your own dataset. Segment filenames use `YYYYMMDDTHHMMSSZ-<8 hexadecimal digits>-<5 digits>.mkv`.

- Run `python3 src/continuity.py --directory "$EUFY_VIDEO_DIR"` for a local continuity report. Create the state directory first.
- Put a compatible MediaPipe Pose Landmarker Lite asset at `pose_landmarker_lite.task` in the state directory and run `python3 src/behavior.py` to analyze finalized segments.
- Run `python3 src/review.py run --no-semantic` to produce the local review, or use `python3 src/activity.py --help` to list annotation and preview commands. The review’s opt-in local inference backend needs its own compatible runtime and model files under `vlm`.

The first publication uses the labels `baseline`, `marked` and `recovery` for new annotations. The source checkout contains no recordings or models. Store input footage, thumbnails, reports and annotations in the local installation.

GitHub Actions runs analysis, timestamp and catalog tests with synthetic video and checks the pose-analysis dependencies without opening a camera.
