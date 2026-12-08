"""Build the IDEaS Counter-UAS Urban Sandbox 2027 application video: runs/demo/application_video.mp4 (1920x1080, 30 fps, MP4).

python runs/demo/build_video.py              # renders the two replays if missing, then assembles the video
python runs/demo/build_video.py --rerender   # renders the replays again first

Footage: two offline replays through src/live_demo.py (via runs/demo/render_clip.py, models and alarm logic unchanged):
  FRED validation recording train/224, 0-62 s, drawn at 1920x1080 (sensor 1280x720)
  our SilkyEvCam recording new runs/live/20261205-161704.raw, two 12.5 s clips: 323.0-335.5 s (flight 1) and
  728.5-741.0 s (flight 2), the 12.5 s stretches of each flight where the drone shows in the most frames (at least 30
  filtered events within 40 px of the hand label over 0.1 s: 85% and 80% of frames; no 25 s stretch passes 56%),
  each replayed from its own start (the 3-of-4 vote starts empty), drawn at 1440x1080 (sensor 640x480),
  with the GRU threshold set for 1 false alarm per minute on December 4's run 2 background (-4.71, from
  python -m src.eval_ours_threshold runs/ours/live.json runs/ours/live_dec5.json) instead of FRED's
The replays are rendered without their track overlay; this script draws the tracks from render_clip's --tracks-out,
one label per group of overlapping boxes, so labels never draw over each other.
Inset: a zoom on the raw events (same 33 ms, same noise filter as the main view). FRED: centred on the CNN box centre
of each 0.5 s window, placed at the window's midpoint. Ours: centred on Max's hand labels
(experiments/labels/20261205-161704_coordinates.txt), because the detector's box is often elsewhere there, and
over the last 0.1 s rather than 33 ms, because a hovering drone leaves few events per 33 ms frame on our camera.
Both paths are linearly interpolated and smoothed with a Gaussian (sigma 0.35 s), held at the ends.
Everything else is plain text cards. Python (numpy, Pillow) and ffmpeg only."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEMO = ROOT / "runs/demo"
PARTS = DEMO / "video_parts"
OUT = DEMO / "application_video.mp4"
W, H, FPS = 1920, 1080, 30
FONT = "/System/Library/Fonts/Helvetica.ttc"
WHITE, GREY, DIM, RED = (255, 255, 255), (200, 200, 200), (150, 150, 150), (230, 40, 40)
TRACK_RED = (255, 40, 40)
MONO = "/System/Library/Fonts/Menlo.ttc"

FRED_REC, FRED_START, FRED_SECONDS = "train/224", 0.0, 62.0
OURS_RAW = ROOT / "new runs/live/20261205-161704.raw"
OURS_CLIPS = {"ours1": (323.0, 12.5), "ours2": (728.5, 12.5)}                 # start s, length s
OURS_LABELS = ROOT / "experiments/labels/20261205-161704_coordinates.txt"
OURS_THRESHOLD = -4.71        # 1 false alarm/min on run 2 (December 4) background, original models: RESULTS_ours_2026-12-05.md
CLIPS = {
    "fred": dict(video=PARTS / "fred224_1080.mp4", csv=PARTS / "fred224.csv", frames=PARTS / "fred224_frames.txt",
                 tracks=PARTS / "fred224_tracks.json",
                 args=["--show-w", "1920", "--source", FRED_REC, "--finder", "cnn", "--speed", "0", "--seconds", str(FRED_SECONDS),
                       "--blade", "off", "--no-tracks"]),
}
for _name, (_start, _secs) in OURS_CLIPS.items():
    CLIPS[_name] = dict(video=PARTS / f"dec5_{_name}_1080.mp4", csv=PARTS / f"dec5_{_name}.csv",
                        frames=PARTS / f"dec5_{_name}_frames.txt", tracks=PARTS / f"dec5_{_name}_tracks.json",
                        args=["--start", str(_start), "--show-w", "1440", "--source", str(OURS_RAW), "--finder", "cnn",
                              "--speed", "0", "--seconds", str(_secs), "--blade", "off", "--no-tracks",
                              "--gru-threshold", str(OURS_THRESHOLD)])


# ---------------------------------------------------------------- text helpers
_fonts = {}


def font(size, bold=False, mono=False):
    key = (size, bold, mono)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(MONO if mono else FONT, size, index=1 if bold else 0)
    return _fonts[key]


def text_w(s, f):
    l, _, r, _ = f.getbbox(s)
    return r - l


def wrap(s, f, width):
    words, lines, cur = [w for w in s.split(" ") if w], [], ""          # split on spaces only: U+00A0 holds "345 Hz" together
    for w in words:
        trial = (cur + " " + w).strip()
        if text_w(trial, f) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def paragraph(d, x, y, s, size, width, fill=WHITE, bold=False, gap=1.32):
    """Draw wrapped text from (x, y) top-left; return the y below it."""
    f = font(size, bold)
    for line in wrap(s, f, width):
        d.text((x, y), line, font=f, fill=fill)
        y += int(size * gap)
    return y


def plate(img, box, alpha=0.72):
    """Darken a rectangle so text over footage stays legible."""
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, img.shape[1]), min(y2, img.shape[0])
    img[y1:y2, x1:x2] = (img[y1:y2, x1:x2] * (1 - alpha)).astype(np.uint8)


def plated_lines(img, x, y, lines, size, pad=12, fill=WHITE, anchor_right=False, bold=False):
    """Lines of text on one dark plate; (x, y) is the plate's top-left (top-right if anchor_right). Returns the plate box."""
    f = font(size, bold)
    lh = int(size * 1.3)
    w = max(text_w(s, f) for s in lines) + 2 * pad
    h = lh * len(lines) + 2 * pad - int(size * 0.3)
    if anchor_right:
        x = x - w
    plate(img, (x, y, x + w, y + h))
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for i, s in enumerate(lines):
        col = fill[i] if isinstance(fill, list) else fill
        d.text((x + pad, y + pad + i * lh), s, font=f, fill=col)
    img[:] = np.asarray(im)
    return x, y, x + w, y + h


# ---------------------------------------------------------------- cards
def blank():
    im = Image.new("RGB", (W, H), (0, 0, 0))
    return im, ImageDraw.Draw(im)


def card_title():
    im, d = blank()
    f1, f2, f3 = font(92, True), font(54), font(44)
    for s, f, y, c in (("Event-camera drone detection", f1, 330, WHITE), ("Max Wen and Chris Cheng", f2, 480, WHITE),
                       ("Application to the Counter-UAS Urban Sandbox 2027", f3, 570, GREY)):
        d.text(((W - text_w(s, f)) // 2, y), s, font=f, fill=c)
    s = "Every clip in this video is real event-camera data, replayed offline through our detector."
    f = font(36)
    d.text(((W - text_w(s, f)) // 2, 860), s, font=f, fill=DIM)
    return np.asarray(im)


def card_bullets(title, items, footer=None):
    im, d = blank()
    d.text((140, 130), title, font=font(64, True), fill=WHITE)
    y = 290
    for s in items:
        d.ellipse((150, y + 18, 166, y + 34), fill=RED)
        y = paragraph(d, 200, y, s, 44, W - 340) + 34
    if footer:
        paragraph(d, 140, 960, footer, 36, W - 280, fill=DIM)
    return np.asarray(im)


def card_pipeline():
    im, d = blank()
    d.text((140, 130), "2. From events to an alarm", font=font(64, True), fill=WHITE)
    boxes = ["Last 0.5 s of events", "CNN proposes one drone box", "GRU reads the events inside the box, in time order",
             "CONFIRMED if 3 of the last 4 windows pass"]
    bw, bh, gap, x0, y0 = 340, 250, 80, 140, 330
    f = font(40)
    for i, s in enumerate(boxes):
        x = x0 + i * (bw + gap)
        d.rounded_rectangle((x, y0, x + bw, y0 + bh), radius=18, outline=RED if i == 3 else WHITE, width=4)
        lines = wrap(s, f, bw - 40)
        ty = y0 + (bh - len(lines) * 52) // 2
        for line in lines:
            d.text((x + (bw - text_w(line, f)) // 2, ty), line, font=f, fill=WHITE)
            ty += 52
        if i < 3:
            ax = x + bw + 12
            ay = y0 + bh // 2
            d.line((ax, ay, ax + gap - 28, ay), fill=WHITE, width=5)
            d.polygon([(ax + gap - 24, ay), (ax + gap - 44, ay - 14), (ax + gap - 44, ay + 14)], fill=WHITE)
    y = 690
    for s in ("A new 0.5 s window starts every 0.25 s, so a confirmation needs at least 1 s of events.",
              "The GRU is a small recurrent network. It checks whether the events in the box behave like a drone's."):
        y = paragraph(d, 140, y, s, 44, W - 280) + 24
    return np.asarray(im)


def card_results():
    im, d = blank()
    d.text((140, 90), "What we have measured", font=font(64, True), fill=WHITE)
    y = 210
    sections = [("FRED, 15 recordings held out from training", [
        "Confirms 51% of drone windows, with 3.3 false alarms per minute after the vote."]),
        ("Our camera, December 5, 2026, same models", [
            "The CNN boxes the drone in 73% of drone windows.",
            "The GRU ranks drone boxes above background boxes with AUC 0.91 (0.5 is chance, 1 is perfect).",
            "At FRED's threshold the GRU passes 8 to 12% of our drone windows; at a threshold set for 1 false alarm "
            "per minute on our December 4 background, 49%."]),
        ("Limits", [
            "In late-afternoon light a moving drone was seen out to about 10 to 15 m; a hovering one mostly only within about 2 m.",
            "A threshold set for 1 false alarm per minute at one site gave 4 to 6 per minute at another."])]
    for head, items in sections:
        d.text((140, y), head, font=font(46, True), fill=RED if head == "Limits" else GREY)
        y += 66
        for s in items:
            y = paragraph(d, 180, y, s, 40, W - 330) + 10
        y += 26
    return np.asarray(im)


def card_plan():
    im, d = blank()
    d.text((140, 120), "Where we are, and the plan", font=font(64, True), fill=WHITE)
    y = paragraph(d, 140, 260, "Now, TRL 4: camera, laptop and detector work together, tested on recorded real flights "
                  "from FRED and from our own camera.", 44, W - 280) + 50
    d.text((140, y), "Plan to complete TRL 5 before March 10, 2027", font=font(46, True), fill=GREY)
    y += 76
    for i, s in enumerate(["Move to a higher-resolution camera with the IMX636 sensor that FRED was recorded on.",
                           "Fine-tune the CNN and GRU on our own flights in urban settings like the Sandbox, with background "
                           "recorded in several places.",
                           "Daylight range tests at 5 to 30 m, scored against the DJI flight log."]):
        d.text((150, y), f"{i + 1}.", font=font(44, True), fill=RED)
        y = paragraph(d, 210, y, s, 44, W - 350) + 22
    s = "Max Wen and Chris Cheng"
    d.text(((W - text_w(s, font(40))) // 2, 960), s, font=font(40), fill=DIM)
    return np.asarray(im)


# ---------------------------------------------------------------- replay data
def render(name):
    c = CLIPS[name]
    cmd = [sys.executable, str(DEMO / "render_clip.py"), *c["args"], "--no-display", "--video", str(c["video"]),
           "--csv-out", str(c["csv"]), "--frames-out", str(c["frames"]), "--tracks-out", str(c["tracks"])]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT, env={**__import__("os").environ, "CV2SHIM_FONT_MULT": "2"})


def windows(path):
    rows = list(csv.DictReader(open(path)))
    w0 = np.array([int(r["window_start_us"]) for r in rows], np.int64)
    box = np.array([[float(r[k]) if r[k] else np.nan for k in ("x1", "y1", "x2", "y2")] for r in rows])
    gru = np.array([int(r["gru_alarm"]) for r in rows])
    voted = np.array([int(r["voted"]) for r in rows])
    return w0, box, gru, voted


def centre_path(w0, box, frame_t, sigma_s=0.35):
    """Smoothed box centre at each frame time (sensor px)."""
    ok = ~np.isnan(box[:, 0])
    tm = (w0[ok] + 250_000) / 1e6                                       # the window's midpoint
    cx = (box[ok, 0] + box[ok, 2]) / 2
    cy = (box[ok, 1] + box[ok, 3]) / 2
    grid = np.arange(frame_t[0] / 1e6 - 2, frame_t[-1] / 1e6 + 2, 1 / FPS)
    gx, gy = np.interp(grid, tm, cx), np.interp(grid, tm, cy)
    k = np.arange(-int(3 * sigma_s * FPS), int(3 * sigma_s * FPS) + 1)
    g = np.exp(-0.5 * (k / (sigma_s * FPS)) ** 2)
    g /= g.sum()
    pad = len(k) // 2
    sx = np.convolve(np.pad(gx, pad, mode="edge"), g, "valid")
    sy = np.convolve(np.pad(gy, pad, mode="edge"), g, "valid")
    ft = frame_t / 1e6
    return np.interp(ft, grid, sx), np.interp(ft, grid, sy)


def load_events(name):
    """Events of the clip (x, y, t, p) and the display noise filter's kept mask, as live_demo computes it."""
    from src import live_demo as ld
    from src.event_kernels import NoiseFilter
    if name == "fred":
        from src import finder_cnn
        x, y, t, p = finder_cnn.load_events(FRED_REC)
        width, height = 1280, 720
        s = max(int(FRED_START * 1e6), int(t[0]))
    else:
        from src.evt3 import read_evt3
        x, y, p, t = read_evt3(OURS_RAW)
        width, height = 640, 480
        start, secs = OURS_CLIPS[name]
        s = int(start * 1e6)
        e = s + int((secs + 1) * 1e6)
        a, b = np.searchsorted(t, [s, e])
        x, y, t, p = (v[a:b] for v in (x, y, t, p))
    x, y, p = x.astype(np.int32), y.astype(np.int32), p.astype(np.float32)
    nf = NoiseFilter(width, height, ld.DENOISE_US)
    kept = np.zeros(len(t), bool)
    edges = np.searchsorted(t, np.arange(s, int(t[-1]) + ld.CHUNK_US, ld.CHUNK_US))
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            kept[a:b] = nf(x[a:b], y[a:b], t[a:b])
    return x, y, t, p, kept, width, height


def inset_image(ev, t_now, cx, cy, crop, size, window_us=33_333):
    from src.event_kernels import event_image
    x, y, t, p, kept, width, height = ev
    x0 = int(round(min(max(cx - crop / 2, 0), width - crop)))
    y0 = int(round(min(max(cy - crop / 2, 0), height - crop)))
    a, b = np.searchsorted(t, [t_now - window_us, t_now + 1])
    k = kept[a:b]
    xs, ys, ps = x[a:b][k] - x0, y[a:b][k] - y0, p[a:b][k]
    img = event_image(xs, ys, ps, crop, crop)[..., ::-1]                # BGR -> RGB
    return np.asarray(Image.fromarray(np.ascontiguousarray(img)).resize((size, size), Image.NEAREST))


def frames_of(path, w, h):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
    p.wait()



def label_path(frame_t, sigma_s=0.35):
    """Smoothed centre of Max's hand-labelled box at each frame time (sensor px), for the inset on our footage."""
    rows = np.array([[float(v) for v in [ln.split(":", 1)[0], *ln.split(":", 1)[1].split(",")[:4]]]
                     for ln in open(OURS_LABELS)])
    tm, cx, cy = rows[:, 0], (rows[:, 1] + rows[:, 3]) / 2, (rows[:, 2] + rows[:, 4]) / 2
    grid = np.arange(frame_t[0] / 1e6 - 2, frame_t[-1] / 1e6 + 2, 1 / FPS)
    gx, gy = np.interp(grid, tm, cx), np.interp(grid, tm, cy)
    k = np.arange(-int(3 * sigma_s * FPS), int(3 * sigma_s * FPS) + 1)
    g = np.exp(-0.5 * (k / (sigma_s * FPS)) ** 2)
    g /= g.sum()
    pad = len(k) // 2
    sx = np.convolve(np.pad(gx, pad, mode="edge"), g, "valid")
    sy = np.convolve(np.pad(gy, pad, mode="edge"), g, "valid")
    return np.interp(frame_t / 1e6, grid, sx), np.interp(frame_t / 1e6, grid, sy)


def draw_tracks(img, tracks, k, top, size=30):
    """The tracker's boxes as live_demo draws them (solid: confirmed in the last 0.3 s; dashed: following the drone on
    events since), each with its trail, plus ONE label per group of overlapping boxes, so labels never overlap.
    k: display px per sensor px. top: the first row free of header text; a label that would go above it goes below the box."""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    f = font(size, True, mono=True)
    boxes = []
    for _id, box, coasting, score, trail in tracks:
        x1, y1, x2, y2 = (np.asarray(box) * k).astype(int)
        x1, y1, x2, y2 = x1 - 4, y1 - 4, x2 + 4, y2 + 4
        if coasting:
            for i in range(x1, x2, 12):
                d.line([(i, y1), (min(i + 6, x2), y1)], fill=TRACK_RED, width=3)
                d.line([(i, y2), (min(i + 6, x2), y2)], fill=TRACK_RED, width=3)
            for j in range(y1, y2, 12):
                d.line([(x1, j), (x1, min(j + 6, y2))], fill=TRACK_RED, width=3)
                d.line([(x2, j), (x2, min(j + 6, y2))], fill=TRACK_RED, width=3)
        else:
            d.rectangle([x1, y1, x2, y2], outline=TRACK_RED, width=3)
        if len(trail) > 1:
            d.line([(px * k, py * k) for px, py in trail], fill=TRACK_RED, width=2)
        boxes.append((x1, y1, x2, y2, coasting, score))
    groups = []                                                         # overlapping boxes (40 px slack) share one label
    for b in sorted(boxes, key=lambda b: b[4]):                         # confirmed boxes first: they lead their group
        for g in groups:
            if any(b[0] < o[2] + 40 and o[0] < b[2] + 40 and b[1] < o[3] + 40 and o[1] < b[3] + 40 for o in g):
                g.append(b)
                break
        else:
            groups.append([b])
    placed = []
    for g in groups:
        x1, y1, x2, y2, coasting, score = g[0]
        gy1, gy2 = min(b[1] for b in g), max(b[3] for b in g)
        text = "DRONE tracking" if coasting else ("DRONE" if score is None else f"DRONE p={1 / (1 + np.exp(-score)):.2f}")
        l, t, r, bt = f.getbbox(text)
        w, h = r - l + 12, bt - t + 12
        lx = int(min(max(min(b[0] for b in g), 0), img.shape[1] - w))
        ly = gy1 - 8 - h
        if ly < top:                                                    # near the top: put the label under the boxes
            ly = gy2 + 8
        for _ in range(4):                                              # still on another label: step down
            if not any(lx < q[2] and q[0] < lx + w and ly < q[3] and q[1] < ly + h for q in placed):
                break
            ly += h + 4
        placed.append((lx, ly, lx + w, ly + h))
        d.rectangle([lx, ly, lx + w, ly + h], fill=(0, 0, 0))
        d.text((lx + 6 - l, ly + 6 - t), text, font=f, fill=TRACK_RED)
    img[:] = np.asarray(im)


# ---------------------------------------------------------------- segments
class Writer:
    def __init__(self, path):
        self.n = 0
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
             "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest", "-map", "0:v", "-map", "1:a",
             "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS),
             "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
        self.n += 1

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def write_card(wr, img, seconds, fade=0.4):
    n = int(round(seconds * FPS))
    nf = int(fade * FPS)
    for i in range(n):
        a = min(1.0, (i + 1) / nf, (n - i) / nf)
        wr.write(img if a >= 1 else (img * a).astype(np.uint8))


def fred_segment(wr):
    c = CLIPS["fred"]
    w0, box, gru, voted = windows(c["csv"])
    ft = np.array([int(v) for v in open(c["frames"])], np.int64)
    tracks = json.loads(Path(c["tracks"]).read_text())
    cx, cy = centre_path(w0, box, ft)
    ev = load_events("fred")
    crop, size = 120, 450                                               # 120 sensor px -> 450: 3.75x sensor, 2.5x the main view
    ix, iy = 24, 130                                                    # top-left: the drone never flies there in 0-62 s
    credit = "FRED dataset, Magrini et al., ACM MM 2025, Apache 2.0  \u00b7  Recorded on Prophesee EVK4, not our camera"
    legend = ["Solid red box: drone CONFIRMED (the GRU passed 3 of the last 4 windows); p is the GRU's probability",
              "Dashed red box: the tracker following the drone on events, for up to 1 s after a confirmation",
              "A confirmation more than 50 pixels from every box starts a new box, so two boxes can overlap briefly"]
    n_frames = min(len(ft), int(round(FRED_SECONDS * FPS)))
    for i, img in enumerate(frames_of(c["video"], W, H)):
        if i >= n_frames:
            break
        t = ft[i]
        decided = (w0 + 500_000) <= t
        plate(img, (0, 0, W, 60), alpha=1.0)                            # one header line; covers live_demo's own banner
        im = Image.fromarray(img)
        ImageDraw.Draw(im).text((24, 9), "Offline replay of pre-recorded real drone flight: FRED validation recording "
                                "train/224", font=font(38, True), fill=WHITE)
        img[:] = np.asarray(im)
        inset = inset_image(ev, t, cx[i], cy[i], crop, size)
        img[iy:iy + size, ix:ix + size] = inset
        img[iy - 3:iy, ix - 3:ix + size + 3] = WHITE
        img[iy + size:iy + size + 3, ix - 3:ix + size + 3] = WHITE
        img[iy:iy + size, ix - 3:ix] = WHITE
        img[iy:iy + size, ix + size:ix + size + 3] = WHITE
        plated_lines(img, ix - 3, iy + size + 10, ["2.5x zoom on the detector's box"], 36)
        plated_lines(img, 24, 740, legend, 32)
        plated_lines(img, W - 24, 670, [f"Windows confirmed: {int(voted[decided].sum())} of {int(decided.sum())}"], 40,
                     anchor_right=True, bold=True)
        lines = ["train/224 was held out from training; it is the clearest of the 15 held-out recordings", credit]
        plated_lines(img, 24, H - 24 - 12 * 2 - int(32 * 1.3) * len(lines) + int(32 * 0.3), lines, 32, fill=GREY)
        draw_tracks(img, tracks[i] or [], W / 1280, top=66)            # last, so boxes stay on top of every plate
        wr.write(img)
    return n_frames


def ours_segment(wr, name, head, caption):
    c = CLIPS[name]
    w0, box, gru, voted = windows(c["csv"])
    ft = np.array([int(v) for v in open(c["frames"])], np.int64)
    tracks = json.loads(Path(c["tracks"]).read_text())
    cx, cy = label_path(ft)
    ev = load_events(name)
    vw = 1440                                                           # 640x480 drawn at 1440x1080, left-aligned
    crop, size = 80, 440                                                # 80 sensor px -> 440: 5.5x sensor, 2.4x the main view
    ix, iy = vw + 20, 60
    for i, raw in enumerate(frames_of(c["video"], vw, H)):
        if i >= len(ft):
            break
        t = ft[i]
        decided = (w0 + 500_000) <= t
        img = np.zeros((H, W, 3), np.uint8)
        img[:, :vw] = raw
        plate(img, (0, 0, vw, 50), alpha=1.0)                           # covers live_demo's own banner
        plated_lines(img, 0, 0, ["Our SilkyEvCam, December 5, 2026, offline replay", head], 40, bold=True,
                     fill=[WHITE, GREY])
        plated_lines(img, 0, H - 120, caption, 36, fill=GREY)
        draw_tracks(img, tracks[i] or [], vw / 640, top=120)
        img[iy:iy + size, ix:ix + size] = inset_image(ev, t, cx[i], cy[i], crop, size, window_us=100_000)
        img[iy - 3:iy, ix - 3:ix + size + 3] = WHITE
        img[iy + size:iy + size + 3, ix - 3:ix + size + 3] = WHITE
        img[iy:iy + size, ix - 3:ix] = WHITE
        img[iy:iy + size, ix + size:ix + size + 3] = WHITE
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        tw = W - ix - 16
        d.text((ix, 10), "2.4x zoom", font=font(36, True), fill=WHITE)
        y = paragraph(d, ix, iy + size + 12, "Last 0.1 s of events around our hand label of the drone, not the "
                      "detector's box", 28, tw, fill=GREY, gap=1.2) + 14
        for s in ("Solid box: CONFIRMED", "Dashed box: tracking", "p: GRU probability"):
            y = paragraph(d, ix, y, s, 32, tw, gap=1.2) + 2
        y = paragraph(d, ix, y + 8, "GRU threshold p = 0.009, set for 1 false alarm per minute on our December 4 background", 28, tw,
                      fill=GREY, gap=1.2) + 12
        n = int(decided.sum())
        for s in (f"This clip: {n} windows", f"CNN boxes: {int((~np.isnan(box[decided, 0])).sum())}",
                  f"GRU passed: {int(gru[decided].sum())}", f"Confirmed: {int(voted[decided].sum())}"):
            d.text((ix, y), s, font=font(32, True), fill=WHITE)
            y += 40
        img[:] = np.asarray(im)
        wr.write(img)
    return len(ft)


def main():
    for name, c in CLIPS.items():
        if "--rerender" in sys.argv or not (c["video"].is_file() and c["csv"].is_file() and c["frames"].is_file()
                                            and c["tracks"].is_file()):
            render(name)
    wr = Writer(OUT)
    write_card(wr, card_title(), 9)
    write_card(wr, card_bullets("1. An event camera reports only change", [
        "Each pixel works on its own. It sends an event, with a microsecond timestamp, when its brightness changes.",
        "A still scene sends almost nothing. A moving drone sends a stream of events.",
        "Our camera: SilkyEvCam VGA (Century Arks), 640 x 480 pixels of 15 µm, with a Computar M0814-MP2 8 mm lens."]), 10)
    write_card(wr, card_pipeline(), 10)
    write_card(wr, card_bullets("3. Trained on a public dataset", [
        "The CNN and GRU were trained on FRED: real drone flights recorded with a Prophesee EVK4 event camera "
        "(IMX636 sensor, 1280 x 720).",
        "15 FRED recordings were held out from training. The next clip is one of them.",
        "An optional check looks for the rotor blade-pass frequency in the box (270 to 345\u00a0Hz for our DJI Mini 4K). "
        "It is off in these clips."], footer="FRED dataset, Magrini et al., ACM MM 2025, Apache 2.0"), 10)
    fred_segment(wr)
    write_card(wr, card_bullets("Our own camera", [
        "SilkyEvCam VGA, December 5, 2026: two 12.5 s clips, one from each flight, at about 4:22 and 4:29 PM ET "
        "(sunset 4:40 PM).",
        "Same CNN and GRU as on FRED. No training on our footage.",
        "One change: the GRU threshold is the one that gave 1 false alarm per minute on background we recorded on "
        "December 4. At this site it gave 5.7 per minute.",
        "The zoom shows the last 0.1 s of events around our hand label of the drone, so it shows the drone even when "
        "the detector misses it."]), 13)
    ours_segment(wr, "ours1", "Clip 1 of 2: first flight",
                 ["DJI Mini 4K, 1.6 to 7.3 m from the takeoff point,", "3.6 to 7.1 m up (DJI flight log)"])
    ours_segment(wr, "ours2", "Clip 2 of 2: second flight",
                 ["DJI Mini 4K, 0.2 to 4.5 m from the takeoff point,", "1.3 to 3.4 m up (DJI flight log)"])
    write_card(wr, card_results(), 24)
    write_card(wr, card_plan(), 16)
    wr.close()
    print(f"{OUT}: {wr.n} frames, {wr.n / FPS:.2f} s")


if __name__ == "__main__":
    main()
