"""Minimal stand-in for the OpenCV calls src/live_demo.py makes when rendering a video headless (no cv2 in this env).
Drawing with Pillow, encoding with ffmpeg (H.264). Images stay BGR uint8; colours are given in the same order."""
import os
import subprocess
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INTER_NEAREST, FONT_HERSHEY_SIMPLEX, LINE_AA, WND_PROP_TOPMOST, WND_PROP_VISIBLE = 0, 0, 16, 5, 4


@lru_cache(None)
def _font(scale):
    mult = float(os.environ.get("CV2SHIM_FONT_MULT", "1"))        # larger labels for high-resolution renders
    return ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", max(8, int(round(scale * 30 * mult))))


def resize(img, size, interpolation=0):
    w, h = size
    ys = (np.arange(h) * img.shape[0] / h).astype(int)
    xs = (np.arange(w) * img.shape[1] / w).astype(int)
    return np.ascontiguousarray(img[ys][:, xs])


def _draw(img, fn):
    im = Image.fromarray(img)
    fn(ImageDraw.Draw(im))
    img[:] = np.asarray(im)


def rectangle(img, p1, p2, color, thickness=1, *a):
    (x1, y1), (x2, y2) = p1, p2
    box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    if thickness < 0:
        _draw(img, lambda d: d.rectangle(box, fill=tuple(color)))
    else:
        _draw(img, lambda d: d.rectangle(box, outline=tuple(color), width=thickness))


def line(img, p1, p2, color, thickness=1, *a):
    _draw(img, lambda d: d.line([tuple(p1), tuple(p2)], fill=tuple(color), width=thickness))


def polylines(img, pts, closed, color, thickness=1, *a):
    for p in pts:
        _draw(img, lambda d: d.line([tuple(map(int, q)) for q in p], fill=tuple(color), width=thickness))


def getTextSize(text, font, scale, thickness):
    l, t, r, b = _font(scale).getbbox(text)
    return (r - l, b - t), max(2, int(scale * 8))


def putText(img, text, org, font, scale, color, thickness=1, *a):
    f = _font(scale)
    _draw(img, lambda d: d.text(org, text, fill=tuple(color), font=f, anchor="ls"))


def VideoWriter_fourcc(*c):
    return 0


class VideoWriter:
    def __init__(self, path, fourcc, fps, size):
        w, h = size
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                   "-crf", "18", "-preset", "medium", "-movflags", "+faststart", str(path)],
                                  stdin=subprocess.PIPE)

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def release(self):
        self.p.stdin.close()
        self.p.wait()


def imwrite(path, img):
    Image.fromarray(img[..., ::-1]).save(path)
    return True


def imshow(*a): raise RuntimeError("no display in the shim: pass --no-display")
def waitKey(*a): return -1
def setWindowProperty(*a): pass
def getWindowProperty(*a): return 1
