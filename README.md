# Multi-Object 3D Trajectory Reconstruction from Uncalibrated Multi-View Video

> Graduation project for Electrical and Computer Engineering at Seoul National University

## Overview

This project reconstructs 3D trajectories of multiple seagulls from two uncalibrated camera viewpoints. The pipeline combines background subtraction, density-based clustering, Kalman-filter tracking, and epipolar geometry to produce robust multi-object 3D reconstructions.

### Pipeline

```
Video Input (2 views)
      │
      ▼
 Background Subtraction + DBSCAN Clustering
      │
      ▼
 2D Centroid Detection (per frame, per view)
      │
      ▼
 SORT Tracking (Kalman Filter + Hungarian Algorithm)
      │
      ▼
 Cross-View Trajectory Matching (Epipolar Cost)
      │
      ▼
 3D Triangulation (Linear DLT)
      │
      ▼
 Visualization (3D plot + 2D overlay)
```

<img src="src/overview.png">

### Key Features

- **Seagull Detection**: Background subtraction with color-based body extraction and DBSCAN clustering to find object centroids
- **2D Tracking**: SORT (Simple Online and Realtime Tracker) using a constant-velocity Kalman filter and Hungarian algorithm for data association
- **Trajectory Matching**: Greedy matching across views using symmetric epipolar distance as cost, with two-pass refinement (strict then loose thresholds)
- **3D Reconstruction**: Linear triangulation via Direct Linear Transform (DLT) using the fundamental matrix
- **Complementary Merging**: Trajectory fragments from different views are merged to fill temporal gaps, producing more robust reconstructions

## Results

<img src="src/3d.gif" width="400">
<img src="src/tracking2deach.gif">

## Project Structure

```
├── config.py                  # Shared constants (paths, ROIs, thresholds)
├── seagull_detection.py       # Centroid detection via background subtraction + DBSCAN
├── sort.py                    # SORT tracker (Kalman filter + Hungarian matching)
├── trajectory_matching.py     # Cross-view trajectory matching + 3D reconstruction
├── reconstruction.py          # Triangulation and epipolar geometry utilities
├── utils.py                   # Video I/O helpers
├── visualize.py               # 3D and 2D result visualization
├── requirements.txt           # Python dependencies
└── src/                       # Media assets for README
```

## Getting Started

### Prerequisites

- Python 3.7+
- Two synchronized video files from different viewpoints

### Installation

```bash
pip install -r requirements.txt
```

### Usage

**1. Detect seagull centroids**

```bash
python seagull_detection.py
```

Outputs `result/centroidInVideo1.npy` and `result/centroidInVideo2.npy`.

**2. Compute the fundamental matrix**

```bash
python calculateF.py
```

Outputs `result/F.npy`.

**3. Track, match, and reconstruct**

```bash
python trajectory_matching.py
```

Runs SORT tracking on both views, matches trajectories across views using epipolar geometry, performs 3D triangulation, and saves results to `result/`.

**4. Visualize**

```bash
# 3D trajectory plot
python visualize.py --three_d

# Side-by-side 2D tracking overlay
python visualize.py --two_d

# Both
python visualize.py --three_d --two_d
```

### Configuration

All tunable parameters are centralized in `config.py`:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `VIDEO1_PATH` / `VIDEO2_PATH` | Input video file paths | `Trial6/Cam1_C0010.mp4` / `Trial6/Cam3_C0007.mp4` |
| `CAM1_ROI` / `CAM2_ROI` | Region of interest per camera | See `config.py` |
| `CAM2_FRAME_OFFSET` | Frame offset for camera synchronization | `856` |
| `BACKGROUND_THRESHOLD` | Background subtraction sensitivity | `30` |
| `BODY_COLOR_THRESHOLD` | White body pixel threshold | `165` |
| `DBSCAN_EPS` / `DBSCAN_MIN_SAMPLES` | DBSCAN clustering parameters | `3` / `6` |
| `SORT_MAX_AGE` | Max frames before a tracker is deleted | `60` |
| `SORT_ASSOCIATE_THRESHOLD` | Max distance for detection-tracker association | `50` |
| `MATCH_COST_THRESHOLD` | Epipolar cost threshold for trajectory matching | `2` |

## Dependencies

- [OpenCV](https://opencv.org/) - Image processing and video I/O
- [NumPy](https://numpy.org/) - Numerical computation
- [SciPy](https://scipy.org/) - Hungarian algorithm and SVD
- [scikit-learn](https://scikit-learn.org/) - DBSCAN clustering
- [FilterPy](https://github.com/rlabbe/filterpy) - Kalman filter implementation
- [Matplotlib](https://matplotlib.org/) - 3D visualization

## References

- Bewley, A., et al. "Simple Online and Realtime Tracking." *ICIP 2016.* ([SORT](https://github.com/abewley/sort))
- Hartley, R. & Zisserman, A. *Multiple View Geometry in Computer Vision.* Cambridge University Press, 2003.
- [3D Reconstruction reference implementation](https://github.com/alyssaq/3Dreconstruction)

## License

The SORT tracker component (`sort.py`) is licensed under the [GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0.html).
