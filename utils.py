import cv2
import numpy as np


def load_video_frame(path, frame_num):
    """Read and return the n-th frame from a video file."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print('Failed to open video')
    if frame_num > cap.get(cv2.CAP_PROP_FRAME_COUNT):
        print('Exceeded total number of frames')
        raise ValueError
    else:
        cap.set(1, frame_num)

    ret, frame = cap.read()
    if ret:
        return frame
    else:
        raise RuntimeError('Failed to read frame {}'.format(frame_num))


def play_video(path, downsample=True, res=(960, 540)):
    """Play video with OpenCV. Press 'q' to quit.

    Args:
        path: video file path
        downsample: whether to resize the video
        res: resolution tuple (width, height)
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print('Failed to open video')

    while cap.isOpened():
        ret, frame = cap.read()
        if downsample:
            frame = cv2.resize(frame, dsize=res)
        if ret:
            cv2.imshow('Frame', frame)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break
        else:
            break

    cap.release()
    cv2.destroyAllWindows()


def making_video(path_out, frames, fps):
    """Write a list of frames to a video file.

    Args:
        path_out: output video path
        frames: list of numpy arrays (BGR images)
        fps: frames per second
    """
    temp = frames[0]
    size = (temp.shape[1], temp.shape[0])
    out = cv2.VideoWriter(path_out, cv2.VideoWriter_fourcc(*'DIVX'), fps, size)
    for frame in frames:
        out.write(frame)
    out.release()
    print("finish making video")
