"""
SORT: A Simple, Online and Realtime Tracker
Copyright (C) 2016 Alex Bewley alex@dynamicdetection.com

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <http://www.gnu.org/licenses/>.
"""
from __future__ import print_function

import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment as linear_assignment
from filterpy.kalman import KalmanFilter

import utils
import config


def convert_x_to_index(x):
    """Extract position [x, y] from Kalman state vector."""
    return np.array([x[0], x[2]]).reshape((1, 2))


class KalmanFilterTracker:
    """Tracks individual objects using a constant velocity Kalman filter."""

    def __init__(self, index, time, tracker_id):
        self.kf = KalmanFilter(dim_x=4, dim_z=2)
        self.kf.F = np.array([[1, 1, 0, 0],
                              [0, 1, 0, 0],
                              [0, 0, 1, 1],
                              [0, 0, 0, 1]])
        self.kf.H = np.array([[1, 0, 0, 0],
                              [0, 0, 1, 0]])

        self.kf.P[1, 1] *= 1000.
        self.kf.P[3, 3] *= 1000.  # high uncertainty for unobservable initial velocities
        self.kf.P *= 10.

        self.kf.x[0] = index[0]
        self.kf.x[2] = index[1]
        self.time_since_update = 0
        self.id = tracker_id
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.time = time - 1

        self.trajectory_history = []
        self.trajectory_history.append(
            np.concatenate(([self.id], index, [self.time, 1])).reshape(1, -1)
        )

    def update(self, index):
        """Update the state vector with observed index."""
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(index)
        self.trajectory_history[-1] = np.concatenate(
            ([self.id], convert_x_to_index(self.kf.x)[0], [self.time, 1])
        ).reshape(1, -1)

    def predict(self):
        """Advance the state vector and return the predicted position."""
        self.time += 1
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(convert_x_to_index(self.kf.x))
        self.trajectory_history.append(
            np.concatenate(([self.id], self.history[-1][0], [self.time, 0])).reshape(1, -1)
        )
        return self.history[-1]

    def get_state(self):
        """Return the current position estimate."""
        return convert_x_to_index(self.kf.x)

    def get_trajectory(self):
        """Return the full trajectory history."""
        return np.concatenate(self.trajectory_history)


def associate_detections_to_trackers(detections, trackers, threshold):
    """Assign detections to tracked objects using Hungarian algorithm.

    Returns:
        matches, unmatched_detections, unmatched_trackers
    """
    if len(trackers) == 0 or len(detections) == 0:
        return (np.empty((0, 2), dtype=int),
                np.arange(len(detections)),
                np.empty((0, 5), dtype=int))

    cost_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)
    for d, det in enumerate(detections):
        for t, trk in enumerate(trackers):
            cost_matrix[d, t] = np.linalg.norm(det - trk)

    matched_indices = linear_assignment(cost_matrix)
    matched_indices = np.hstack((matched_indices[0].reshape(-1, 1),
                                 matched_indices[1].reshape(-1, 1)))

    unmatched_detections = [d for d in range(len(detections))
                           if d not in matched_indices[:, 0]]
    unmatched_trackers = [t for t in range(len(trackers))
                         if t not in matched_indices[:, 1]]

    # Filter out matched pairs with cost above threshold
    matches = []
    for m in matched_indices:
        if cost_matrix[m[0], m[1]] > threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))

    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


class Sort:
    """SORT: Simple Online and Realtime Tracker."""

    def __init__(self, max_age=config.SORT_MAX_AGE, min_hits=config.SORT_MIN_HITS,
                 associate_th=config.SORT_ASSOCIATE_THRESHOLD):
        self.max_age = max_age
        self.min_hits = min_hits
        self.trackers = []
        self.frame_count = 0
        self.deleted_trackers = []
        self.num_trk = 0
        self.associate_th = associate_th

    def update(self, dets):
        """Update trackers with new detections.

        Args:
            dets: numpy array of detections [[x, y], ...]
        Returns:
            Array of active tracker states [[x, y, id], ...]
        """
        self.frame_count += 1

        # Get predicted locations from existing trackers
        trks = np.zeros((len(self.trackers), 2))
        to_del = []
        ret = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1]]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)

        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            dets, trks, self.associate_th
        )

        # Update matched trackers with assigned detections
        for t, trk in enumerate(self.trackers):
            if t not in unmatched_trks:
                d = matched[np.where(matched[:, 1] == t)[0], 0]
                trk.update(dets[d, :][0])

        # Create and initialise new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanFilterTracker(dets[i, :], self.frame_count, self.num_trk)
            self.num_trk += 1
            self.trackers.append(trk)

        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            ret.append(np.concatenate((d, [trk.id])).reshape(1, -1))
            i -= 1
            # Remove dead tracklet
            if trk.time_since_update > self.max_age:
                self.deleted_trackers.append(self.trackers.pop(i))

        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 3))


if __name__ == '__main__':
    np_load_old = np.load
    np.load = lambda *a, **k: np_load_old(*a, allow_pickle=True, **k)

    roi2 = config.CAM2_ROI

    images = []
    data = np.load(config.CENTROID2_PATH)
    tracker = Sort()
    tracklist = [[] for _ in range(1000)]

    for i in range(data.shape[0]):
        full = utils.load_video_frame(config.VIDEO2_PATH, i + config.CAM2_FRAME_OFFSET)
        frame = full[roi2['ymin']:roi2['ymax'], roi2['xmin']:roi2['xmax'], :]
        centers = np.array(data[i])

        trackers = tracker.update(centers)
        for d in trackers:
            d = d.astype(np.int32)
            color = config.COLORS[d[2] % len(config.COLORS)]
            x, y = d[0], d[1]

            for t in tracklist[d[2]]:
                cv2.circle(frame, (t[0], t[1]), 1, color, 1)

            cv2.circle(frame, (x, y), 6, color, 1)
            cv2.putText(frame, str(d[2]), (x - 10, y - 20), 0, 0.5, color, 2)
            tracklist[d[2]].append(d)
        images.append(frame)

    utils.making_video('tracking2.mp4', images, config.VIDEO_FPS)
