"""Step through a sequence with its area labels (segments.yaml) to check and adjust the borders.

    uv run python scripts/view_segments.py --seq radomia_test1

Each frame is shown with its number and area label, and a timeline strip at the bottom shows all
areas with the current frame marked. Keys:
    right / d   next frame          left / a   previous frame
    up / w      +10 frames          down / s   -10 frames
    n           next border         p          previous border
    space       play / pause        m          print the frame number (to copy into segments.yaml)
    r           reload segments.yaml after editing it          q / Esc    quit
The slider at the top jumps anywhere in the video.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from analyse_run import area_colour  # scripts/ is on sys.path when this file is run

from slam.evaluation import area_labels
from slam.io import load_segments, load_sequence

ROOT = Path(__file__).resolve().parents[1]
WINDOW = "segments"
KEYS = {
    "next": {ord("d"), 65363, 2555904},
    "prev": {ord("a"), 65361, 2424832},  # arrows: GTK / Windows
    "up": {ord("w"), 65362, 2490368},
    "down": {ord("s"), 65364, 2621440},
}


def hex_to_bgr(colour):
    return tuple(int(colour[i : i + 2], 16) for i in (5, 3, 1))


def borders(labels):
    """Frames where the label differs from the frame before: the first frame of each new area."""
    return np.flatnonzero(labels[1:] != labels[:-1]) + 1


def timeline(labels, colours, k, width, height=28):
    """A strip with one coloured column per frame and a black marker at frame k."""
    n = len(labels)
    cols = (np.arange(width) * n // width).clip(0, n - 1)
    strip = np.array([hex_to_bgr(colours[labels[c]]) for c in cols], dtype=np.uint8)
    strip = np.repeat(strip[None], height, axis=0)
    x = int(k * width / n)
    cv2.rectangle(
        strip, (max(x - 1, 0), 0), (min(x + 1, width - 1), height - 1), (0, 0, 0), -1
    )
    return strip


def render(frames, labels, colours, k, width=1280):
    """Frame k scaled to `width`, with frame number, label and the timeline strip."""
    img = cv2.imread(str(frames[k][1]))
    img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])))
    edges = borders(labels)
    nxt = edges[edges > k]
    text = f"frame {k} / {len(frames) - 1}   {labels[k].replace('_', ' ')}" + (
        f"   (next border: {nxt[0]})" if len(nxt) else ""
    )
    cv2.rectangle(
        img, (0, 0), (width, 40), (255, 255, 255), -1
    )  # readable on any image
    cv2.rectangle(img, (8, 10), (28, 30), hex_to_bgr(colours[labels[k]]), -1)
    cv2.putText(
        img, text, (38, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA
    )
    return np.vstack([img, timeline(labels, colours, k, width)])


def main():
    parser = argparse.ArgumentParser(
        description="Check the area borders of a sequence."
    )
    parser.add_argument("--seq", required=True, help="folder name under data/")
    parser.add_argument("--start", type=int, default=0, help="first frame shown")
    args = parser.parse_args()

    seq_dir = ROOT / "data" / args.seq
    frames = load_sequence(seq_dir)
    ids = np.arange(len(frames))

    def load_labels():
        labels = area_labels(ids, load_segments(seq_dir))
        return labels, area_colour(labels)

    labels, colours = load_labels()
    state = {"k": min(args.start, len(frames) - 1)}
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar(
        "frame", WINDOW, state["k"], len(frames) - 1, lambda v: state.update(k=v)
    )
    playing, shown = False, None
    while True:
        k = state["k"]
        if (
            k,
            id(labels),
        ) != shown:  # redraw only when the frame (or the labels) changed
            cv2.imshow(WINDOW, render(frames, labels, colours, k))
            shown = (k, id(labels))
        key = cv2.waitKeyEx(33)  # poll keys ~30 times a second (also the play speed)
        if (
            key in (ord("q"), 27)
            or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        ):
            break
        edges = borders(labels)
        if key == -1 and playing or key in KEYS["next"]:
            k += 1
        elif key in KEYS["prev"]:
            k -= 1
        elif key in KEYS["up"]:
            k += 10
        elif key in KEYS["down"]:
            k -= 10
        elif key == ord("n") and np.any(edges > k):
            k = int(edges[edges > k][0])
        elif key == ord("p") and np.any(edges < k):
            k = int(edges[edges < k][-1])
        elif key == ord(" "):
            playing = not playing
        elif key == ord("m"):
            print(f"frame {k}: {labels[k]}")
        elif key == ord("r"):
            labels, colours = load_labels()
            print("segments.yaml reloaded")
        state["k"] = int(np.clip(k, 0, len(frames) - 1))
        cv2.setTrackbarPos("frame", WINDOW, state["k"])
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
