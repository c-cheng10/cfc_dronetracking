"""Live focus check for the event camera: turn the lens's focus ring until the score peaks.

python -m src.focus_check                 # the camera; point it at a blinking target
python -m src.focus_check --target        # also show a blinking checkerboard (drag it to another screen; f: full screen)
python -m src.focus_check --check         # check the score on synthetic blur, no camera

An event camera sees only change, so the target has to blink: a screen flashing a checkerboard (--target), or a printed
pattern lit by a torch switched on and off. Put it at the distance you will fly at and inside the box in the middle of
the view, open the iris (f/1.4-f/2 indoors), and turn the focus ring slowly through the peak: the score rises, peaks
and falls, and the trace along the bottom shows where the peak was. r resets the best score; q or Esc quits.

The score is the mean squared Sobel gradient of the last --window-ms of events in the box, counted per pixel and divided
by their mean count per active pixel, x100. Sharper edges raise it; a brighter blink or a longer window barely does.
Isolated noise events are filtered out first, as in the live demo (src/event_kernels.py). Compare scores only within
one session: they depend on the target and its distance.
"""

import argparse
import time
from collections import deque

import cv2
import numpy as np

from src.camera import device_events, open_camera
from src.event_kernels import NoiseFilter, count_frame, event_image, warm_up

CHUNK_US = 10_000
DENOISE_US = 5_000                    # as src/live_demo.py
MIN_ACTIVE = 300                      # pixels in the box with an event, below which there is no score
SHOW_W = 960
VIEW, TARGET = "focus check", "focus target"
RED, WHITE, GREY = (0, 0, 255), (235, 235, 235), (110, 110, 110)


def sharpness(counts):
    """Mean squared Sobel gradient of an event-count image, normalised by the mean count of its active pixels, x100.
    None when too few pixels fired to say."""
    active = counts > 0
    if active.sum() < MIN_ACTIVE:
        return None
    n = counts / counts[active].mean()
    gx = cv2.Sobel(n, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(n, cv2.CV_32F, 0, 1, ksize=3)
    return 100 * float(np.mean(gx * gx + gy * gy))


def checkerboard(height, width, square):
    yy, xx = np.mgrid[0:height, 0:width]
    return np.where((xx // square + yy // square) % 2 == 0, 255, 0).astype(np.uint8)


def text(img, s, x, y, scale, colour=WHITE, thick=2):
    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def render(base, box, score, best, history, rate):
    """The event view with the scored box; beside it a x3 inset of the box's centre and the score; under both the
    score's trace over the last ~10 s, its top line the best so far."""
    height, width = base.shape[:2]
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    inset = cv2.resize(base[cy - 40:cy + 40, cx - 60:cx + 60], (360, 240), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(base, (x0, y0), (x1, y1), RED, 1)
    view = cv2.resize(base, (SHOW_W, int(height * SHOW_W / width)), interpolation=cv2.INTER_NEAREST)
    vh, panel_x, trace_h = view.shape[0], SHOW_W + 10, 110
    canvas = np.zeros((vh + trace_h, SHOW_W + 380, 3), np.uint8)
    canvas[:vh, :SHOW_W] = view
    canvas[10:250, panel_x:panel_x + 360] = inset
    cv2.rectangle(canvas, (panel_x - 1, 9), (panel_x + 360, 250), GREY, 1)
    cv2.putText(canvas, "middle of the box, x3", (panel_x, 272), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1, cv2.LINE_AA)
    if score is None:
        text(canvas, "no score:", panel_x, 330, 0.9)
        text(canvas, "blink a target in the box", panel_x, 365, 0.7)
    else:
        text(canvas, f"focus {score:.1f}", panel_x, 340, 1.3, thick=3)
        text(canvas, f"best {best:.1f}", panel_x, 380, 0.8)
        cv2.rectangle(canvas, (panel_x, 395), (panel_x + int(360 * score / best), 413), RED, -1)
        cv2.rectangle(canvas, (panel_x, 395), (panel_x + 360, 413), GREY, 1)
    for i, line in enumerate((f"{rate / 1e3:.0f}k events/s (noise filtered)", "turn the ring slowly through the peak",
                              "r: reset best    q or Esc: quit")):
        cv2.putText(canvas, line, (panel_x, 460 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    if best:
        top, w = vh + 10, canvas.shape[1]
        cv2.line(canvas, (0, top), (w, top), GREY, 1)
        pts = [(int(i * w / history.maxlen), int(top + (trace_h - 20) * (1 - s / best))) for i, s in enumerate(history) if s is not None]
        for a, b in zip(pts, pts[1:]):
            cv2.line(canvas, a, b, RED, 2, cv2.LINE_AA)
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-ms", type=float, default=500, help="events scored at once (default 500: 2 blinks at 4 Hz)")
    ap.add_argument("--roi", type=float, default=0.5, help="side of the scored box as a fraction of the view")
    ap.add_argument("--target", action="store_true", help="also show a blinking checkerboard window")
    ap.add_argument("--blink-hz", type=float, default=4.0, help="checkerboard blinks per second")
    ap.add_argument("--seconds", type=float, help="stop after this many seconds")
    ap.add_argument("--check", action="store_true", help="check the score on synthetic blur and exit")
    args = ap.parse_args()
    if args.check:
        return _check()

    warm_up()
    device, width, height = open_camera()
    noise = NoiseFilter(width, height, DENOISE_US)
    rw, rh = int(width * args.roi), int(height * args.roi)
    box = ((width - rw) // 2, (height - rh) // 2, (width + rw) // 2, (height + rh) // 2)
    window_us = int(args.window_ms * 1000)
    chunks, history = deque(), deque(maxlen=200)                    # 200 draws at 20 Hz: the trace spans 10 s
    best, scored, last_draw = None, 0, 0.0
    cv2.namedWindow(VIEW, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowProperty(VIEW, cv2.WND_PROP_TOPMOST, 1)
    if args.target:
        board, black, full = checkerboard(600, 800, 50), np.zeros((600, 800), np.uint8), False
        cv2.namedWindow(TARGET, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TARGET, 800, 600)
    print(f"focus check: {width}x{height} | box {rw}x{rh} px in the middle | {args.window_ms:g} ms of events per score")
    start = time.perf_counter()
    try:
        for ev in device_events(device, CHUNK_US):
            if not len(ev):
                continue
            x, y, t, p = ev["x"].astype(np.int32), ev["y"].astype(np.int32), ev["t"].astype(np.int64), ev["p"].astype(np.float32)
            keep = noise(x, y, t)
            now = int(t.max())
            chunks.append((x[keep], y[keep], p[keep], now))
            while chunks[0][3] < now - window_us:
                chunks.popleft()
            wall = time.perf_counter()
            if wall - last_draw < 1 / 20:
                continue
            last_draw = wall
            xs, ys, ps = (np.concatenate([c[k] for c in chunks]) for k in range(3))
            counts = count_frame(xs, ys, ps, width, height).sum(0, dtype=np.float32)
            score = sharpness(counts[box[1]:box[3], box[0]:box[2]])
            history.append(score)
            if score is not None:
                scored += 1
                best = score if best is None else max(best, score)
            cv2.imshow(VIEW, render(event_image(xs, ys, ps, width, height), box, score, best, history, len(xs) / (window_us / 1e6)))
            if args.target:
                cv2.imshow(TARGET, board if int((wall - start) * 2 * args.blink_hz) % 2 == 0 else black)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(VIEW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                best = None
                history.clear()
            if key == ord("f") and args.target:
                full = not full
                cv2.setWindowProperty(TARGET, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
            if args.seconds and wall - start > args.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
    print(f"scored {scored} of {len(history)} recent draws; best focus {best:.1f}" if best is not None else "no score: nothing blinked in the box")


def _check():
    """A blinking 10:1 checkerboard through Gaussian blur, with events at a log-contrast threshold: the score must fall
    as the blur grows, at either threshold (a weaker or stronger blink)."""
    rng = np.random.default_rng(0)
    board = np.where(checkerboard(240, 320, 8) > 0, 1.0, 0.1).astype(np.float32)
    blurs = (0.5, 1.0, 1.5, 2.0, 3.0)
    print("blur sigma (px):  " + "  ".join(f"{s:6.1f}" for s in blurs))
    for threshold in (0.15, 0.3):
        scores = []
        for sigma in blurs:
            lit = cv2.GaussianBlur(board, (0, 0), sigma)
            change = np.abs(np.log(lit) - np.log(0.1))              # screen on -> off: lit squares drop to the dark level
            counts = np.zeros(lit.shape, np.float32)
            for _ in range(4):                                      # 4 transitions, threshold varying per pixel
                counts += np.floor(change / (threshold * (1 + 0.1 * rng.standard_normal(lit.shape))).clip(0.05))
            counts += rng.poisson(0.02, lit.shape)                  # leftover noise
            scores.append(sharpness(counts))
        print(f"threshold {threshold:4.2f}:  " + "  ".join(f"{s:6.1f}" for s in scores))
        assert all(a > b for a, b in zip(scores, scores[1:])), "score must fall as blur grows"
    print("ok: the score falls monotonically with blur")


if __name__ == "__main__":
    main()
