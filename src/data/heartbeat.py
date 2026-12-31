"""Download and read the heartbeat annotations for the second-dataset test.

    python -m src.data.heartbeat            # download what is missing, check SHA-256, print a summary

Only annotation files are fetched (about 20 MB), into data/heartbeat/:
  ltafdb  Long-Term AF Database, 84 recordings, .atr (beats and rhythm, manually checked), 128 Hz
          https://physionet.org/content/ltafdb/1.0.0/
  afdb    MIT-BIH AF Database, 25 recordings, .qrs (beats, uncorrected automatic detector) and
          .atr (rhythm, manual), 250 Hz. Held out: the final test set.
          https://physionet.org/content/afdb/1.0.0/
Both use the Open Data Commons Attribution License v1.0.
"""

import hashlib
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data" / "heartbeat"
SOURCE = "https://physionet.org/files/{}/1.0.0/{}"
DATABASES = {"ltafdb": {"beats": "atr", "rhythm": "atr", "hz": 128}, "afdb": {"beats": "qrs", "rhythm": "atr", "hz": 250}}
# annotation codes that mark a heartbeat (normal, bundle branch block, atrial, ventricular, paced, ...)
BEATS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 25, 30, 31, 34, 35, 38, 41}


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def download():
    """Fetch missing files and check every file against PhysioNet's SHA-256 list."""
    for name, spec in DATABASES.items():
        folder = ROOT / name
        folder.mkdir(parents=True, exist_ok=True)
        wanted = {spec["beats"], spec["rhythm"]}
        lines = [line.split(None, 1) for line in fetch(SOURCE.format(name, "SHA256SUMS.txt")).decode().splitlines() if line.strip()]
        sums = {file.strip(): digest for digest, file in lines if "/" not in file and file.strip().rsplit(".", 1)[-1] in wanted}

        def get(file):
            path = folder / file
            data = path.read_bytes() if path.exists() else fetch(SOURCE.format(name, file))
            if hashlib.sha256(data).hexdigest() != sums[file]:
                raise ValueError(f"{name}/{file}: checksum mismatch")
            if not path.exists():
                path.write_bytes(data)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(get, sums))
        print(f"{name}: {len(sums)} files match PhysioNet's checksums", flush=True)


def read_annotations(path):
    """MIT annotation format. Returns [sample, code, text] per annotation."""
    words = np.frombuffer(path.read_bytes(), dtype="<u2")
    i = sample = 0
    out = []
    while i < len(words):
        code, value = int(words[i]) >> 10, int(words[i]) & 1023
        i += 1
        if code == 0 and value == 0:
            break
        if code == 59:                       # SKIP: a 32-bit signed jump in the next two words
            jump = (int(words[i]) << 16) | int(words[i + 1])
            sample += jump - (1 << 32) if jump >> 31 else jump
            i += 2
        elif code == 63:                     # AUX: text attached to the previous annotation
            out[-1][2] = words[i:i + (value + 1) // 2].tobytes()[:value].decode("latin1").strip("\0 ")
            i += (value + 1) // 2
        elif code not in (60, 61, 62):       # NUM, SUB and CHN carry nothing used here
            sample += value
            out.append([sample, code, ""])
    return out


def load(database, record):
    """(beat times in s, [(start in s, rhythm)]) for one recording. Rhythms look like "(AFIB" and "(N"."""
    spec, folder = DATABASES[database], ROOT / database
    beats = read_annotations(folder / f"{record}.{spec['beats']}")
    rhythm = beats if spec["beats"] == spec["rhythm"] else read_annotations(folder / f"{record}.{spec['rhythm']}")
    return (np.array([a[0] for a in beats if a[1] in BEATS]) / spec["hz"],
            [(a[0] / spec["hz"], a[2]) for a in rhythm if a[2].startswith("(")])


def summary(database):
    beats, hours, patients = 0, Counter(), Counter()
    for path in sorted((ROOT / database).glob(f"*.{DATABASES[database]['beats']}")):
        times, rhythm = load(database, path.stem)
        beats += len(times)
        own = Counter()
        for (start, name), (end, _) in zip(rhythm, rhythm[1:] + [(max(times[-1], rhythm[-1][0]), "")]):
            own[name] += (end - start) / 3600
        hours.update(own)
        share = own["(AFIB"] / sum(own.values())
        patients["only AF" if share > 0.99 else "no AF" if share < 0.001 else "both"] += 1
    print(f"{database}: {beats:,} beats, recordings {dict(patients)}, hours {({k: round(float(v), 1) for k, v in hours.most_common(4)})}")


if __name__ == "__main__":
    download()
    for database in DATABASES:
        summary(database)
