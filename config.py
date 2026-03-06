"""Shared configuration constants for multitrack 3D reconstruction pipeline."""

# Video paths
VIDEO1_PATH = 'Trial6/Cam1_C0010.mp4'
VIDEO2_PATH = 'Trial6/Cam3_C0007.mp4'

# Region of Interest (ROI) for each camera
CAM1_ROI = {'xmin': 1200, 'xmax': 2400, 'ymin': 1000, 'ymax': 1600}
CAM2_ROI = {'xmin': 1600, 'xmax': 2800, 'ymin': 900, 'ymax': 1500}

# Camera 2 frame offset (synchronization)
CAM2_FRAME_OFFSET = 856

# Detection parameters
BACKGROUND_FRAMES = 100
BACKGROUND_THRESHOLD = 30
BODY_COLOR_THRESHOLD = 165
DBSCAN_EPS = 3
DBSCAN_MIN_SAMPLES = 6

# SORT tracker parameters
SORT_MAX_AGE = 60
SORT_MIN_HITS = 5
SORT_ASSOCIATE_THRESHOLD = 50

# Trajectory matching parameters
MATCH_COST_THRESHOLD = 2
MATCH_TIME_OVERLAP_TH_STRICT = 20
MATCH_HITS_TH_STRICT = 10
MATCH_TIME_OVERLAP_TH_LOOSE = 10
MATCH_HITS_TH_LOOSE = 5

# Visualization
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (127, 127, 255), (255, 0, 255), (255, 127, 255),
    (127, 0, 255), (127, 0, 127), (127, 10, 255), (0, 255, 127),
]

# Result paths
RESULT_DIR = 'result'
CENTROID1_PATH = 'result/centroidInVideo1.npy'
CENTROID2_PATH = 'result/centroidInVideo2.npy'
F_MATRIX_PATH = 'result/F.npy'
TRAJECTORY_3D_PATH = 'result/trajactory_3d_list.npy'
TRAJECTORY_2D_PATH = 'result/trajactory_2d_each_list.npy'

# Video output
VIDEO_FPS = 5
