"""Labelling tool: event recording underneath, phone video on top, keyframed boxes on a timeline. Runs in a browser.

python -m src.label_tool --raw runs/live/20261204-151756.raw --video C:/Users/maxsi/Downloads/IMG_2779.MOV
then open http://127.0.0.1:8765  (how to use it: docs/LABEL_TOOL.md)

The first start re-encodes the phone video (about 15 min, see prepare.py) and caches the events; later starts take
seconds. Keyframes save as you go to experiments/labels/<stamp>.json (a copy every 2 minutes in runs/label/backup/).
Export writes the training files (export.py).
"""

import argparse
import datetime
import json
import re
import shutil
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from src.label_tool import export, prepare
from src.label_tool.frames import FrameStore

STATIC = Path(__file__).parent / "static"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
RATE_BIN_US = 100_000
BACKUP_EVERY_S = 120


class Session:
    def __init__(self, raw, video):
        self.raw = Path(raw)
        self.stamp = re.sub(r"_cut$", "", self.raw.stem)
        ev, self.width, self.height = prepare.load_events(self.raw)
        self.events_npy = prepare.events_path(self.raw)
        self.t = np.ascontiguousarray(ev["t"])
        self.ev = ev
        cut = prepare.cut_record(self.raw)
        self.cuts_s = [list(c) for c in cut["cut_s"]] if cut else []
        self.duration_s = float(self.t[-1]) / 1e6
        self.clock_start = datetime.datetime.strptime(self.stamp, "%Y%m%d-%H%M%S").astimezone()
        self.rate = np.bincount(self.t // RATE_BIN_US).tolist()
        self.video_path, self.video, self.frames = None, None, None
        if video:
            self.video_path, meta = prepare.ensure_video(video)
            offset = None
            if meta.get("creation_time"):
                offset = (datetime.datetime.fromisoformat(meta["creation_time"]) - self.clock_start).total_seconds()
                if abs(offset) > 6 * 3600:                         # another day, or no real clock: start it at 0
                    print(f"video clock is {offset:.0f} s from the events; ignoring it")
                    offset = None
            self.video = {"url": "/video", "name": Path(meta["source"]).stem, "fps": meta["fps"],
                          "frames": meta["frames"], "duration_s": meta["frames"] / meta["fps"], "size": meta["size"],
                          "creation_time": meta.get("creation_time"), "offset_guess_s": offset}
            self.frames = FrameStore(self.video_path, meta["frames"])
        self.project_path = export.LABELS / f"{self.stamp}.json"
        self.last_backup = 0.0

    def info(self):
        project = json.loads(self.project_path.read_text()) if self.project_path.exists() else None
        return {"stamp": self.stamp, "raw": str(self.raw), "width": self.width, "height": self.height,
                "n_events": int(len(self.t)), "duration_s": self.duration_s,
                "clock_start": self.clock_start.isoformat(), "cuts_s": self.cuts_s,
                "rate": {"bin_s": RATE_BIN_US / 1e6, "counts": self.rate}, "video": self.video,
                "project": project, "project_file": str(self.project_path), "label_rate": export.LABEL_RATE,
                "class_name": export.CLASS_NAME}

    def chunk(self, t0, t1):
        """Events with t0 <= t < t1 as one buffer: u32 n, u32 0, then t (u32 us), x (u16), y (u16), p (u8) arrays."""
        a, b = np.searchsorted(self.t, [t0, t1])
        ev = self.ev[a:b]
        n = b - a
        return b"".join([np.array([n, 0], np.uint32).tobytes(), self.t[a:b].tobytes(),
                         np.ascontiguousarray(ev["x"]).tobytes(), np.ascontiguousarray(ev["y"]).tobytes(),
                         np.ascontiguousarray(ev["p"]).tobytes()])

    def save(self, project):
        self.project_path.parent.mkdir(parents=True, exist_ok=True)
        if self.project_path.exists() and time.time() - self.last_backup > BACKUP_EVERY_S:
            backup = prepare.OUT / "backup" / self.stamp / f"{datetime.datetime.now():%Y%m%d-%H%M%S}.json"
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.project_path, backup)
            self.last_backup = time.time()
        project["saved"] = datetime.datetime.now().isoformat(timespec="seconds")
        tmp = self.project_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(project, indent=1) + "\n")
        tmp.replace(self.project_path)
        return project["saved"]


def handler(session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send(self, body, ctype="application/json", status=HTTPStatus.OK):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path == "/":
                    self.send((STATIC / "index.html").read_bytes(), TYPES[".html"])
                elif url.path.startswith("/static/"):
                    f = STATIC / url.path[len("/static/"):]
                    if f.resolve().parent != STATIC.resolve() or not f.exists():
                        return self.send({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
                    self.send(f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))
                elif url.path == "/api/session":
                    self.send(session.info())
                elif url.path == "/api/events":
                    q = parse_qs(url.query)
                    self.send(session.chunk(int(q["t0"][0]), int(q["t1"][0])), "application/octet-stream")
                elif url.path == "/video" and session.video_path:
                    self.send_video(session.video_path)
                elif url.path == "/api/frame" and session.frames:
                    jpg = session.frames.get(int(parse_qs(url.query)["k"][0]))
                    if jpg is None:
                        return self.send({"error": "not ready"}, status=HTTPStatus.NOT_FOUND)
                    self.send(jpg, "image/jpeg")
                elif url.path == "/api/status":
                    f = session.frames
                    self.send({"frames_ready": f.ready if f else 0, "frames_total": f.n if f else 0,
                               "frames_error": f.error if f else None})
                else:
                    self.send({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass

        def send_video(self, path):
            size = path.stat().st_size
            start, end = 0, size - 1
            m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m:
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:
                    start = size - int(m.group(2))
                end = min(end, size - 1)
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    block = f.read(min(left, 1 << 20))
                    if not block:
                        break
                    self.wfile.write(block)
                    left -= len(block)

        def do_PUT(self):
            if urlparse(self.path).path != "/api/project":
                return self.send({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
            project = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not isinstance(project.get("keyframes"), list):
                return self.send({"error": "no keyframes list"}, status=HTTPStatus.BAD_REQUEST)
            self.send({"saved": session.save(project)})

        def do_POST(self):
            if urlparse(self.path).path != "/api/export":
                return self.send({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 2) or b"{}")
            if not session.project_path.exists():
                return self.send({"error": "nothing saved yet"}, status=HTTPStatus.BAD_REQUEST)
            project = json.loads(session.project_path.read_text())
            try:
                summary = export.export(project, session.info(), session.events_npy,
                                        body.get("class_name") or export.CLASS_NAME)
            except Exception as e:                                     # report it in the page
                return self.send({"error": f"{type(e).__name__}: {e}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            self.send(summary)

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="runs/live/<stamp>.raw or <stamp>_cut.raw")
    ap.add_argument("--video", type=Path, help="the phone video (.MOV); re-encoded once to runs/label/")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    session = Session(args.raw, args.video)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(session))
    url = f"http://127.0.0.1:{args.port}"
    print(f"label tool: {session.raw.name} ({len(session.t):,} events, {session.duration_s:.1f} s)"
          + (f" + {session.video['name']}" if session.video else "") + f" -> {url}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
