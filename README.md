# Real-Time Object Detection & Tracking

A real-time computer vision application built with **YOLO26, ByteTrack, OpenCV, and CUDA** for object detection, multi-object tracking, and live analytics.

The application uses an iPhone camera through Camo as the video source and runs inference on an NVIDIA GeForce GTX 1650.

## Features

- YOLO26 object detection
- ByteTrack multi-object tracking
- Persistent tracking IDs
- Object and class counting
- Live FPS and analytics overlay
- iPhone camera integration
- CUDA GPU acceleration
- Configurable inference settings
- 720p performance optimization

## Performance

Benchmarked on an NVIDIA GeForce GTX 1650:

| Pipeline | Resolution | FPS |
|---|---:|---:|
| YOLO26 | 640 | 23.79 |
| YOLO26 + BoT-SORT | 640 | 6.72 |
| YOLO26 + ByteTrack | 640 | 21.93 |
| Full pipeline | 3840×2160 | 7.90 |
| Full pipeline | 1280×720 | 17.33 |

ByteTrack was selected for the final application after benchmarking both tracking approaches.

## Tech Stack

`Python` · `YOLO26` · `OpenCV` · `PyTorch` · `CUDA` · `ByteTrack`

## Project Structure

```text
ObjectDetection2026/
├── src/
│   └── webcam_detection.py
├── notebooks/
│   ├── 01_setup_test.ipynb
│   ├── 02_video_detection_and_tracking.ipynb
│   ├── 03_object_counting.ipynb
│   ├── 04_analytics_video.ipynb
│   └── 05_performance_optimization.ipynb
├── datasets/
├── input/
├── models/
├── output/
├── config.yaml
├── requirements.txt
└── README.md
```

## Setup

```powershell
git clone <repository-url>
cd ObjectDetection2026

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

Place `yolo26n.pt` inside:

```text
models/yolo26n.pt
```

Configure the camera and inference settings in `config.yaml`.

Run:

```powershell
python src/webcam_detection.py
```

Press `Q` to exit.

## Notes

The current implementation uses the pretrained YOLO26 model and has not been custom-trained for a specific dataset.

Performance will vary depending on camera resolution, lighting, scene complexity, and hardware.

## License

For educational and portfolio use.