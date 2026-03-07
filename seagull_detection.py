import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

import utils
import config


def mean_of_frames(video, start_frame, end_frame, xmin, xmax, ymin, ymax):
    """Compute background image by averaging frames."""
    print("getting background")
    first_frame = utils.load_video_frame(video, start_frame)
    first_frame = first_frame[ymin:ymax, xmin:xmax, :]
    frame_sum = np.zeros(first_frame.shape)
    n = end_frame - start_frame
    for i in range(n):
        if i % 25 == 0:
            print(i, ">>>>")
        frame = utils.load_video_frame(video, start_frame + i)
        frame = frame[ymin:ymax, xmin:xmax, :]
        frame_sum = frame_sum + frame
    mean = (frame_sum / n).astype('uint8')
    print('finish')
    return mean


def get_mask(img, background, threshold):
    """Background subtraction via absolute difference."""
    diff = cv2.absdiff(img, background)
    diff = diff.mean(axis=2)
    mask = diff > threshold
    mask = mask[:, :, np.newaxis]
    return mask


def get_body_mask_by_color(img, threshold):
    """Extract white body regions by color threshold."""
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.ndim == 1:
        gray = img
    mask = gray > threshold
    mask = mask[:, :, np.newaxis]
    return mask


def visualize_detection(img, mask, alpha=0.5):
    """Overlay detection mask on image in red."""
    if mask.ndim == 2:
        mask = mask[:, :, np.newaxis]
    if mask.dtype != 'bool':
        mask = mask.astype('bool')
    mask_inv = np.invert(mask)
    mask = mask.astype(np.uint8)
    mask_inv = mask_inv.astype(np.uint8)
    red = np.zeros(img.shape, dtype='uint8')
    red[:] = 255, 0, 0
    fg = red * mask
    bg = img * mask_inv
    output = fg + bg
    plt.imshow(img)
    plt.imshow(output, alpha=alpha)


def get_centroid(frame, mean, plot=True):
    """Detect seagull centroids using background subtraction and DBSCAN clustering."""
    centroid = np.empty((0, 2))
    kernel = np.array([[0, 1, 0],
                       [1, 1, 1],
                       [0, 1, 0]], np.uint8)
    if plot:
        plt.imshow(frame)

    mask = get_mask(frame, mean, config.BACKGROUND_THRESHOLD)
    seagull = frame * mask.astype('uint8')

    body = get_body_mask_by_color(seagull, config.BODY_COLOR_THRESHOLD)
    body = body.astype('uint8')
    # Dilate to connect wing-separated body parts
    body = cv2.dilate(body, kernel, iterations=1)

    # Cluster individual objects with DBSCAN
    nonzero_index = np.transpose(np.nonzero(body))
    features = nonzero_index
    clustering = DBSCAN(eps=config.DBSCAN_EPS, min_samples=config.DBSCAN_MIN_SAMPLES).fit(features)

    core_samples_mask = np.zeros_like(clustering.labels_, dtype=bool)
    core_samples_mask[clustering.core_sample_indices_] = True
    labels = clustering.labels_
    unique_labels = set(labels)

    for i, k in enumerate(unique_labels):
        if k == -1:  # noise
            break
        class_member_mask = (labels == k)
        xy = nonzero_index[class_member_mask & core_samples_mask]
        x = xy[:, 1].mean()
        y = xy[:, 0].mean()
        centroid = np.append(centroid, np.array([[x, y]]), axis=0)
        if plot:
            plt.plot(x, y, 'o', markerfacecolor='blue', markeredgecolor="None", markersize=5, alpha=1)
            plt.text(x, y, i)
    return centroid


if __name__ == '__main__':
    roi1 = config.CAM1_ROI
    roi2 = config.CAM2_ROI

    frame1 = utils.load_video_frame(config.VIDEO1_PATH, 0)
    frame2 = utils.load_video_frame(config.VIDEO2_PATH, config.CAM2_FRAME_OFFSET)
    frame_num = 200

    frame1 = frame1[roi1['ymin']:roi1['ymax'], roi1['xmin']:roi1['xmax'], :]
    mean1 = mean_of_frames(config.VIDEO1_PATH, 0, config.BACKGROUND_FRAMES,
                           roi1['xmin'], roi1['xmax'], roi1['ymin'], roi1['ymax'])

    frame2 = frame2[roi2['ymin']:roi2['ymax'], roi2['xmin']:roi2['xmax'], :]
    mean2 = mean_of_frames(config.VIDEO2_PATH, config.CAM2_FRAME_OFFSET,
                           config.CAM2_FRAME_OFFSET + config.BACKGROUND_FRAMES,
                           roi2['xmin'], roi2['xmax'], roi2['ymin'], roi2['ymax'])

    centroid_in_video1 = []
    centroid_in_video2 = []

    print("getting centroids")
    for i in range(frame_num):
        if i % 25 == 0:
            print(i, ">>>>")
        f1 = utils.load_video_frame(config.VIDEO1_PATH, i)
        f2 = utils.load_video_frame(config.VIDEO2_PATH, config.CAM2_FRAME_OFFSET + i)
        f1 = f1[roi1['ymin']:roi1['ymax'], roi1['xmin']:roi1['xmax'], :]
        f2 = f2[roi2['ymin']:roi2['ymax'], roi2['xmin']:roi2['xmax'], :]
        centroid1 = get_centroid(f1, mean1, plot=False)
        centroid2 = get_centroid(f2, mean2, plot=False)
        centroid_in_video1.append(centroid1)
        centroid_in_video2.append(centroid2)
    np.save(config.CENTROID1_PATH, centroid_in_video1)
    np.save(config.CENTROID2_PATH, centroid_in_video2)
