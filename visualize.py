import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

import utils
import config


def main():
    parser = argparse.ArgumentParser(description='visualize')
    parser.add_argument('--three_d', action='store_true')
    parser.add_argument('--two_d', action='store_true')
    args = parser.parse_args()

    np_load_old = np.load
    np.load = lambda *a, **k: np_load_old(*a, allow_pickle=True, **k)

    if args.three_d:
        visualize_3d()

    if args.two_d:
        visualize_2d()


def visualize_3d():
    """Generate 3D trajectory visualization video."""
    trajectory_3d_list = np.load(config.TRAJECTORY_3D_PATH)
    frames = []
    colors = plt.cm.prism(np.linspace(0, 1, 100))

    fig = plt.figure(figsize=(15, 15))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlabel('x axis')
    ax.set_xlim(0, -150)
    ax.set_ylabel('y axis')
    ax.set_ylim(20, -130)
    ax.set_zlabel('z axis')
    ax.set_zlim(0, -150)
    ax.view_init(elev=70, azim=90)

    for i in range(len(trajectory_3d_list[0])):
        for j, t in enumerate(trajectory_3d_list):
            tripoints3d = t[i]
            if tripoints3d[-1] == 0:
                continue
            color = colors[j % 100]
            ax.plot(tripoints3d[0], tripoints3d[1], tripoints3d[2],
                    marker='o', markerfacecolor=tuple(color),
                    markeredgecolor=tuple(color), markersize=1)

        canvas = FigureCanvas(fig)
        canvas.draw()
        now = np.array(canvas.renderer._renderer)
        now = cv2.cvtColor(now, cv2.COLOR_RGB2BGR)
        frames.append(now)

    utils.making_video('result/3d.mp4', frames, config.VIDEO_FPS)


def visualize_2d():
    """Generate side-by-side 2D tracking visualization video."""
    trajectory_2d_each_list = np.load(config.TRAJECTORY_2D_PATH)
    roi1 = config.CAM1_ROI
    roi2 = config.CAM2_ROI

    frames = []

    for i in range(len(trajectory_2d_each_list[0])):
        full1 = utils.load_video_frame(config.VIDEO1_PATH, i)
        full2 = utils.load_video_frame(config.VIDEO2_PATH, i + config.CAM2_FRAME_OFFSET)
        frame1 = full1[roi1['ymin']:roi1['ymax'], roi1['xmin']:roi1['xmax'], :]
        frame2 = full2[roi2['ymin']:roi2['ymax'], roi2['xmin']:roi2['xmax'], :]

        for j, t in enumerate(trajectory_2d_each_list):
            traj = t[i]
            pts1 = traj[0:2]
            pts2 = traj[2:4]

            if pts1[0] < 0 or pts2[0] < 0:
                continue

            x1, y1 = pts1[0].astype(np.int32), pts1[1].astype(np.int32)
            x2, y2 = pts2[0].astype(np.int32), pts2[1].astype(np.int32)
            color = config.COLORS[j % len(config.COLORS)]

            cv2.circle(frame1, (x1, y1), 6, color, 1)
            cv2.putText(frame1, str(j), (x1 - 10, y1 - 20), 0, 0.5, color, 2)
            cv2.circle(frame2, (x2, y2), 6, color, 1)
            cv2.putText(frame2, str(j), (x2 - 10, y2 - 20), 0, 0.5, color, 2)

        frame = cv2.hconcat((frame1, frame2))
        frames.append(frame)

    utils.making_video('result/tracking2deach.mp4', frames, config.VIDEO_FPS)


if __name__ == '__main__':
    main()
