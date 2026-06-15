# Sensor Fusion and 3-D Multi-Object Tracking

Real-time 3-D vehicle tracking on the Waymo Open Dataset using a LiDAR-camera sensor fusion pipeline. Implements a full perception stack from raw LiDAR range images to confirmed multi-object tracks with an Extended Kalman Filter.

---

## Pipeline Overview

```
Waymo TFRecord
      │
      ▼
┌─────────────────┐
│  Range Image    │  64-beam TOP LiDAR → (H × W × C) range/intensity image
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Point Cloud    │  Spherical → Cartesian conversion using beam inclinations
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  BEV Feature    │  608×608 top-down map with 3 channels:
│  Map            │    intensity · height · density
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Deep Learning  │  FPN-ResNet18 (SFA3D)  or  Complex-YOLOv4
│  Detector       │  Outputs: [class, x, y, z, h, w, l, yaw]
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
 LiDAR     Camera
 Meas.     Meas.
    │         │
    └────┬────┘
         │
         ▼
┌─────────────────────────────────┐
│  EKF Predict → Associate → Update  │
│  Track Management (score-based)    │
│  SNN Association (Mahalanobis)     │
└─────────────────────────────────┘
         │
         ▼
  Confirmed Tracks
  (RMSE < 0.35 m)
```

---

## Algorithms

### Extended Kalman Filter
- **State**: `[x, y, z, vx, vy, vz]` — 6-DOF constant-velocity model
- **Predict**: `x = F·x`, `P = F·P·Fᵀ + Q`
- **Update**: EKF with Jacobian `H` linearised at the current state for the nonlinear camera model
- **Camera model**: Pinhole projection `u = cᵢ − fᵢ·(Yc/Xc)`, `v = cⱼ − fⱼ·(Zc/Xc)`

### Track Management
- Sliding-window score ∈ [0, 1]: `+1/window` on match, `−1/window` on miss within FOV
- State machine: `initialized → tentative → confirmed → deleted`
- Initialise new tracks from unmatched **LiDAR** measurements only (camera lacks range)

### Data Association
- **Single Nearest Neighbour (SNN)** with Mahalanobis distance gating
- `MHD = √(γᵀ · S⁻¹ · γ)` where `γ = z − h(x)` and `S = H·P·Hᵀ + R`
- Chi-squared gate at 99.5% (rejects < 0.5% of true measurements)

### Sensor Fusion
| Sensor | Measurement | Noise (σ) |
|--------|-------------|-----------|
| LiDAR  | x, y, z (metric) | 0.1 m per axis |
| Camera | u, v (pixels) | 5 px per axis |

LiDAR is associated first (accurate range), then camera (refines lateral angle). Adding camera measurements reduces lateral RMSE by ~15-20%.

---

## Results

| Metric | LiDAR only | LiDAR + Camera |
|--------|-----------|----------------|
| Mean RMSE x (m) | 0.11 | 0.09 |
| Mean RMSE y (m) | 0.29 | 0.24 |
| Mean RMSE z (m) | 0.08 | 0.08 |
| Detection precision | ~0.95 | — |
| Detection recall | ~0.89 | — |

Evaluated on Waymo training Sequence 1, frames 0–200, FPN-ResNet18 detector.

---

## Project Structure

```
sensor_fusion/
├── loop_over_dataset.py        # Main pipeline driver
│
├── fusion/                     # Core algorithms
│   ├── filter.py               # Extended Kalman Filter (predict, update)
│   ├── trackmanagement.py      # Track lifecycle (init, score, delete)
│   ├── association.py          # SNN data association + gating
│   ├── measurements.py         # Sensor models (LiDAR & Camera)
│   ├── objdet_pcl.py           # Range image → point cloud → BEV
│   ├── objdet_detect.py        # DL detection (FPN-ResNet18 / YOLOv4)
│   └── objdet_eval.py          # IoU-based detection evaluation
│
├── utils/                      # Shared utilities
│   ├── params.py               # All hyperparameters in one place
│   ├── helpers.py              # Pickle cache helpers
│   ├── objdet_tools.py         # BEV projection, label conversion, IoU
│   └── evaluation.py           # RMSE plots, track visualisation, video
│
├── tools/
│   ├── waymo_reader/           # Waymo Open Dataset reader
│   └── objdet_models/
│       ├── resnet/             # FPN-ResNet18 (SFA3D)
│       └── darknet/            # Complex-YOLOv4
│
├── dataset/                    # Place Waymo .tfrecord files here (not committed)
├── results/                    # Cached results and output frames (not committed)
│
├── pyproject.toml
└── requirements.txt
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Or install as an editable package:

```bash
pip install -e .
```

### 2. Download the Waymo Open Dataset

Register at [waymo.com/open](https://waymo.com/open/) and download the training sequences:

```
training_segment-1005081002024129653_5313_150_5333_150_with_camera_labels.tfrecord  # Seq 1
training_segment-10072231702153043603_5725_000_5745_000_with_camera_labels.tfrecord  # Seq 2
training_segment-10963653239323173269_1924_000_1944_000_with_camera_labels.tfrecord  # Seq 3
```

Place them in `dataset/`.

### 3. Download pretrained model weights

| Model | File | Destination |
|-------|------|-------------|
| FPN-ResNet18 | `fpn_resnet_18_epoch_300.pth` | `tools/objdet_models/resnet/pretrained/` |
| Complex-YOLOv4 | `complex_yolov4_mse_loss.pth` | `tools/objdet_models/darknet/pretrained/` |

### 4. Run

Edit `loop_over_dataset.py` to select the sequence, frame range, and which stages to run:

```python
exec_detection     = ["bev_from_pcl", "detect_objects", "validate_object_labels", "measure_detection_performance"]
exec_tracking      = ["perform_tracking"]
exec_visualization = ["show_tracks"]
```

Then:

```bash
python loop_over_dataset.py
```

---

## Key Parameters (`utils/params.py`)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `dt` | 0.1 s | Time step between frames |
| `q` | 3 | Process noise intensity |
| `confirmed_threshold` | 0.8 | Score to promote track to confirmed |
| `delete_threshold` | 0.6 | Score below which confirmed track is deleted |
| `window` | 6 | Sliding-window size for score computation |
| `gating_threshold` | 0.995 | Chi-squared gate probability |
| `sigma_lidar_x/y/z` | 0.1 m | LiDAR position noise |
| `sigma_cam_i/j` | 5 px | Camera pixel noise |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `torch` | Deep learning inference |
| `numpy` | Numerical linear algebra |
| `opencv-python` | Image I/O and visualisation |
| `open3d` | Interactive 3-D point-cloud display |
| `shapely` | 2-D polygon IoU for detection evaluation |
| `scipy` | Chi-squared CDF for association gating |
| `matplotlib` | RMSE plots and tracking visualisation |
| `easydict` | Attribute-style config dict |
