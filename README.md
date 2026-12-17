
# AI-Based Fire and Smoke Detection System

An AI-powered computer vision system designed to detect fire and smoke in open-field mining and industrial environments using drone-based camera feeds.

The project uses YOLO26 for real-time object detection, with an initial focus on RGB camera imagery. Future development will explore thermal infrared imaging to improve detection capabilities under different environmental and lighting conditions.

---

## 1. Project Overview

The objective of this project is to develop a reliable fire and smoke detection system capable of identifying potential fire hazards from aerial drone footage.

The system aims to:
- Detect visible flames and smoke.
- Identify small, distant and faint fire or smoke regions.
- Minimize false detections caused by dust, fog, clouds, sunlight and vehicle exhaust.
- Perform inference on recorded videos and live camera feeds.
- Eventually deploy the detection model on an onboard edge computing device.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| YOLO26 | Fire and smoke object detection |
| Roboflow | Dataset management and annotation |
| OpenCV | Video processing and camera integration |
| PyTorch | Model development and inference |
| Google Colab | GPU-based model training |
| GitHub | Version control and collaboration |
| Raspberry Pi 5 | Edge computing platform |
| Raspberry Pi AI HAT+ (26 TOPS) | Hardware-accelerated inference |

## 3. Detection Classes

The initial model focuses on two object classes.

| Class ID | Class Name | Description |
|---|---|---|
| 0 | Fire | Visible flames and fire regions |
| 1 | Smoke | Visible smoke plumes |

Negative images are also included during training. These contain no visible fire or smoke and help reduce false-positive detections.

Examples include:
- Dust clouds
- Vehicle exhaust
- Fog
- Clouds
- Sunlight
- Normal mining operations

## 4. Dataset Collection

The initial dataset is focused on RGB images.

### Initial Dataset Target

| Category | Target Images |
|---|---:|
| Fire | 1,000 |
| Smoke | 1,000 |
| Total | 2,000 |

These are preliminary targets and may change depending on dataset quality, diversity and model performance.

### Dataset Requirements

Priority is given to:
- Aerial and drone perspectives.
- Open-field mining environments.
- Small and distant flames.
- Thin, faint, dark and white smoke.
- Different camera angles and distances.
- Different lighting and environmental conditions.
- Normal scenes that could cause false detections.

### Dataset Split

| Split | Percentage |
|---|---:|
| Training | 70% |
| Validation | 20% |
| Testing | 10% |

All external datasets must be checked for licensing, image quality and annotation compatibility.

## 5. Model Development

YOLO26 is being used as the initial object detection architecture.

The development process consists of:

1. Dataset collection.
2. Image inspection and cleaning.
3. Bounding-box annotation.
4. Dataset versioning through Roboflow.
5. Model training.
6. Model evaluation.
7. Inference testing.
8. Model optimization for edge deployment.

### Model Evaluation Metrics

The model will be evaluated using:

- Precision
- Recall
- Mean Average Precision (mAP)
- False-positive rate
- Missed detections
- Inference speed (FPS)

## 6. Inference

The trained RGB model can be used for two initial inference modes.

### A. Video Inference

The system accepts a recorded video file and processes it frame by frame.

Features:
- Fire and smoke detection.
- Bounding-box visualization.
- Confidence scores.
- Annotated video output.
- FPS monitoring.

### B. Live Inference

The system accepts a live camera feed and performs continuous object detection.

The initial implementation uses OpenCV for video capture and Ultralytics for YOLO26 inference.

### Run Inference

Install dependencies:

```bash
pip install -r requirements.txt
```

Run inference on a video:

```bash
python inference.py --source videos/test_video.mp4
```

Run inference using a webcam:

```bash
python inference.py --source 0
```

Press `Q` to stop inference.

## 7. Hardware Deployment

The intended deployment platform is:

**Raspberry Pi 5 + Raspberry Pi AI HAT+ (26 TOPS)**

The AI HAT+ uses a Hailo-8 neural network accelerator to accelerate compatible deep learning models.

### Planned Deployment Workflow

1. Export the trained YOLO26 model.
2. Convert and compile the model into Hailo-compatible format.
3. Transfer the compiled model to Raspberry Pi 5.
4. Configure HailoRT and the required software dependencies.
5. Connect the drone camera.
6. Run hardware-accelerated inference.
7. Evaluate performance under actual operating conditions.

Note: The original PyTorch `.pt` checkpoint is not directly executed by the Hailo accelerator. Model conversion and compilation are required.

## 8. Future Development

The project will gradually expand beyond RGB-based detection.

### Thermal Infrared Integration

A thermal infrared camera is planned as an additional imaging source.

Potential benefits:
- Improved fire detection in low-light conditions.
- Detection of heat signatures.
- Additional information for distinguishing potential fire hazards.

Separate thermal dataset collection and evaluation will be required.

### Multimodal Detection

Future development may explore combining RGB and thermal infrared information.

Possible approaches:
- Independent RGB and thermal detection models.
- Late fusion of model predictions.
- Multimodal feature fusion.

The final approach will be selected based on accuracy, inference speed and hardware limitations.

### Additional Improvements

- Real-time fire alerts.
- GPS-based hazard location.
- Drone-based continuous monitoring.
- False-positive reduction.
- Edge inference optimization.
- Field testing in mining environments.

## 9. Project Structure

```text
Fire-Smoke-Detection/
│
├── dataset/
│   ├── images/
│   ├── labels/
│   └── data.yaml
│
├── weights/
│   └── best.pt
│
├── videos/
│   └── test_video.mp4
│
├── inference.py
├── requirements.txt
├── README.md
│
└── results/
    └── annotated_video.mp4
```

The directory structure may evolve as the project develops.

## 10. Performance Targets

The following are initial engineering targets for live inference.

| Metric | Target |
|---|---:|
| Minimum inference speed | 10 FPS |
| Desired inference speed | 20 FPS |
| Excellent inference speed | 30 FPS |
| Detection classes | 2 |

Actual performance will depend on model size, input resolution, hardware acceleration and video processing overhead.

## 11. Version Control

GitHub is used to manage:
- Python source code.
- Model configuration files.
- Dataset documentation.
- Evaluation reports.
- Deployment scripts.

Large model weights and datasets should be managed separately using appropriate storage or Git LFS rather than committed directly to the repository.

## 12. Team

**AI and Computer Vision Team**

Project focus: Fire and smoke detection using computer vision and deep learning.

---

## Project Status

The project is currently in the RGB model development and inference testing phase.

Upcoming milestones:
- [x] Initial RGB dataset preparation and model training.
- [x] Initial video and live inference implementation.
- [ ] Performance optimization.
- [ ] Model evaluation on aerial drone footage.
- [ ] Raspberry Pi 5 + AI HAT+ deployment.
- [ ] Thermal infrared dataset collection.
- [ ] RGB and thermal integration.
- [ ] Real-world field testing.
