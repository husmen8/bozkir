"""Find the usable stretches of long walking or drone videos and turn them into
COLMAP-posed frame sets for gsplat. Separate from the tile pipeline.

    python clipminer.py serve [--out DIR] [--port 8765]  # queue page: paste links, review, extract
    python clipminer.py run QUEUE.txt [--out DIR]        # the same queue without the page
    python clipminer.py scan VIDEO_DIR [--out DIR]       # local files: shots, coarse pass, review
    python clipminer.py rewindow [NAME ...] [--out DIR]  # new window settings on cached passes, no decoding
    python clipminer.py extract [--out DIR] [--data ~/data]  # every approved window
    python clipminer.py timings [--out DIR]              # measured speeds against expectations

DIR defaults to /mnt/d/bozkir-data/search/clipminer (D: drive), or $CLIPMINER_OUT. Videos,
caches, review pages and extracted scenes all go there; scenes are linked into
--data (~/data/<scene>) so ~/train.sh finds them.

Queue lines (page box or QUEUE.txt), one item each:
    URL [mm:ss-mm:ss] [name]
With a range, only that part (plus 5 s each side) is downloaded.

download  yt-dlp, at most 2 at once. VP9 or H.264 up to 2160p, never AV1.
          A download archive (URL + range) prevents repeats; partial full
          downloads resume. meta.json per video keeps title, uploader, URL,
          licence, duration and range for crediting; anything not marked
          Creative Commons is flagged.
skim      PySceneDetect content shots on a 320 px proxy, shots under 40 s
          dropped; a 1 fps, 512 px pass decoded with NVDEC (keyframes only on
          CPU when ffmpeg has no cuda hwaccel): SegFormer-B0 (ADE20K) class
          shares, horizon height, Farneback flow, brightness, cached in
          <video>/coarse.npz. 60/120/180 s windows inside shots are scored and
          the top 5 non-overlapping ones go to <video>/review.html. Turning
          (sideways motion of tracked corners between the 1 fps samples,
          <video>/turning.npy) adds a bonus: switchbacks and look-arounds show
          the same ground from several directions.
extract   Approved windows only: full resolution at 10 fps, the sharpest frame
          (variance of Laplacian) of every 1/3 s, then a frame is kept when
          tracked features moved a median 6% of the width since the last kept
          one (threshold adapted to land at 150-400 frames). COLMAP: single
          OPENCV camera, sequential matching, global mapping (GLOMAP) with
          incremental mapping as fallback. Writes DIR/scenes/<video>_w<n>/images
          and sparse/0, linked as <data>/<video>_w<n> for ~/train.sh.

Every stage appends its real duration to timings.jsonl.
Needs ffmpeg/ffprobe, torch, transformers, scenedetect, yt-dlp, opencv-python
and pycolmap.
"""
import argparse
import base64
import html
import http.server
import io
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path

try:
    import cv2
except ImportError:      # runs in WSL; elsewhere only --help and imports are needed (the test suite)
    cv2 = None
import numpy as np
from PIL import Image

VIDEO_EXT = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}
SEGFORMER = "nvidia/segformer-b0-finetuned-ade-512-512"
COARSE_W = 512
MIN_SHOT = 15.0
# content threshold: the default 27 cut continuous handheld footage at fast pans and
# motion blur (an uncut 4 min walk came out as 6-19 shots); 40 kept it whole and
# still found the cuts of an edited hike video
SHOT_THRESHOLD = 40.0
WINDOWS = (15, 30, 60)
STEP = 5
TOP = 5
# ADE20K class names grouped by role
GROUND = {"earth", "rock", "grass", "sand", "path", "field", "dirt track", "land"}
FOREGROUND_ONLY = {"mountain", "hill"}   # counted as ground in the lower half of the frame only
SKY = {"sky"}
PERSON = {"person"}
BUILDING = {"building", "house", "skyscraper", "hovel", "tower"}
WATER = {"water", "sea", "river", "lake", "waterfall"}
CAR = {"car", "truck", "bus", "van", "minibike", "bicycle"}
# score weights and limits
BAD_WEIGHT = 3.0
FLOW_BAND = (0.01, 0.20)     # median flow per second as a share of the width: a steady walk
FLOW_WEIGHT = 0.5
JUMP = 0.06                  # brightness change between samples counted as a jump
JUMP_WEIGHT = 0.5
BAD_LIMITS = {"person": 0.005, "car": 0.005, "building": 0.02}
# turning: switchbacks and look-arounds show the same ground from several directions
TURN_WEIGHT = 0.3            # score bonus at full turning
TURN_FULL = 2.0              # total heading change over the window, in image widths, for the full bonus
# extraction
FPS = 10
GROUP = 1 / 3
MOVE = 0.06
TARGET = (150, 400)
COMBINED_MAX = 400  # frames in one combined run: exhaustive matching grows with the square
SIFT_MAX = 2000
# downloads
PAD = 5
DOWNLOADS = 2
FORMAT = ("bv*[vcodec^=vp9][height<=2160]/bv*[vcodec^=vp09][height<=2160]/"
          "bv*[vcodec^=avc1][height<=2160]/bv*[vcodec^=h264][height<=2160]/"
          "b[vcodec!^=?av01][height<=?2160]/b[vcodec!^=?av01]")  # "?": hosts that do not report the codec
CC = re.compile(r"creative commons|creativecommons|\bcc[ -]?(by|0|zero)|public ?domain|publicdomain", re.I)
# rough expected speeds (seconds of work per second of video, or per frame), replaced by measurements
EXPECT = {"skim": (180 / 3600, 360 / 3600), "skim_cpu": (900 / 3600, 1800 / 3600),
          "extract": (180 / 120, 300 / 120), "colmap": (600 / 300, 1200 / 300)}
# work files and videos live on D: (outside WSL's virtual disk, which sits on C: and never shrinks)
DEFAULT_OUT = os.environ.get("CLIPMINER_OUT") or ("/mnt/d/bozkir-data/search/clipminer" if Path("/mnt/d").is_dir() else "~/clipminer")
STATUSES = ["queued", "downloading", "downloaded", "skimming", "ready for review", "approved",
            "extracting", "extracted", "registered", "error"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def clock(s):
    s = int(max(0, s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def secs(t):
    parts = [float(p) for p in t.split(":")]
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))


# ---------------------------------------------------------------- timings

class Timings:
    def __init__(self, out):
        self.path = Path(out) / "timings.jsonl"
        self.lock = threading.Lock()

    def add(self, **row):
        row["when"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def rows(self):
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def rate(self, stage, per="video_s"):
        """Measured seconds of work per unit, or the middle of the expectation."""
        rs = [r for r in self.rows() if r["stage"] == stage and r.get(per)]
        if rs:
            return sum(r["wall_s"] for r in rs) / sum(r[per] for r in rs)
        lo, hi = EXPECT.get(stage, (0, 0))
        return (lo + hi) / 2


# ---------------------------------------------------------------- video io

def has_cuda_decode():
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-hwaccels"], capture_output=True, text=True).stdout
        return "cuda" in out.split()
    except OSError:
        return False


HW = None


def hw():
    global HW
    if HW is None:
        HW = has_cuda_decode()
        if not HW:
            log("ffmpeg lists no cuda hwaccel: coarse pass decodes keyframes only on the CPU")
    return HW


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,codec_name,r_frame_rate:format=duration", "-of", "json", str(video)],
                         capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)
    s = d["streams"][0]
    num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    return {"width": s["width"], "height": s["height"], "codec": s["codec_name"],
            "fps": num / den if den else 0, "duration": float(d["format"]["duration"])}


def frames(video, vf, size, start=None, length=None, keyframes=False, pix_fmt="rgb24"):
    """RGB frames as numpy arrays; NVDEC through -hwaccel cuda when ffmpeg has it."""
    cmd = ["ffmpeg", "-v", "error"]
    if hw():
        cmd += ["-hwaccel", "cuda"]
    elif keyframes:
        cmd += ["-skip_frame", "nokey"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video)]
    if length is not None:
        cmd += ["-t", f"{length:.3f}"]
    cmd += ["-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
    w, h = size
    n = w * h * 3
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=n * 2)
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.wait()


def scaled(info, width):
    h = int(round(info["height"] * width / info["width"] / 2)) * 2
    return width, h


# ---------------------------------------------------------------- skim

def shots(video, work, gate=None):
    """Shot boundaries in seconds: PySceneDetect's content detector on every frame,
    decoded with NVDEC at 256 px and piped in, so no proxy file is written."""
    cache = work / "shots.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from scenedetect import ContentDetector, FrameTimecode
    info = probe(video)
    size = scaled(info, 256)
    det = ContentDetector(threshold=SHOT_THRESHOLD)
    cuts, i = [], 0
    for f in frames(video, f"scale={size[0]}:{size[1]},format=bgr24", size, pix_fmt="bgr24"):
        cuts += [c.seconds for c in det.process_frame(FrameTimecode(i, info["fps"]), f.copy()) or []]
        i += 1
        if gate and i % 250 == 0:
            gate()
    dur = i / info["fps"] if i else info["duration"]
    bounds = [0.0] + sorted(cuts) + [dur]
    found = [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]
    cache.write_text(json.dumps(found))
    return found


class Segmenter:
    def __init__(self):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = SegformerImageProcessor.from_pretrained(SEGFORMER)
        # fp32: in fp16, batches of 16 overflow to NaN and every pixel becomes class 0
        self.model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER).to(self.dev).eval()
        names = {i: n.lower() for i, n in self.model.config.id2label.items()}

        def ids(group):
            return [i for i, n in names.items() if n in group or n.split(",")[0].strip() in group]

        self.ids = {k: ids(v) for k, v in [("ground", GROUND), ("fore", FOREGROUND_ONLY), ("sky", SKY),
                                            ("person", PERSON), ("building", BUILDING), ("water", WATER),
                                            ("car", CAR)]}

    def __call__(self, batch):
        x = self.proc(images=list(batch), return_tensors="pt")["pixel_values"].to(self.dev)
        with self.torch.no_grad():
            logits = self.model(pixel_values=x).logits
        if self.torch.isnan(logits).any():
            raise RuntimeError("SegFormer returned NaN")
        lab = logits.argmax(1).cpu().numpy()
        out = []
        for m in lab:
            h = m.shape[0]
            share = {k: float(np.isin(m, v).mean()) for k, v in self.ids.items()}
            fore = float(np.isin(m[h // 2:], self.ids["fore"]).sum() / m.size)
            sky = np.isin(m, self.ids["sky"])
            cols = sky.any(0)
            # horizon: median over sky columns of the lowest sky row, from the top; 0 = no sky (looking down)
            horizon = float(np.median(h - 1 - np.argmax(sky[::-1, cols], 0)) / h) if cols.any() else 0.0
            out.append({"ground": share["ground"] + fore, "sky": share["sky"], "person": share["person"],
                        "building": share["building"], "water": share["water"], "car": share["car"],
                        "horizon": horizon})
        return out


def coarse(video, work, seg, info, progress=None):
    """1 fps samples: class shares, horizon, flow, brightness, and a 512 px JPEG each."""
    cache = work / "coarse.npz"
    if cache.exists():
        return dict(np.load(cache))
    size = scaled(info, COARSE_W)
    fdir = work / "frames"
    fdir.mkdir(exist_ok=True)
    rows, prev, batch, idx = [], None, [], []

    def flush():
        for r, extra in zip(seg(batch), idx):
            rows.append({**r, **extra})
        batch.clear()
        idx.clear()

    for i, f in enumerate(frames(video, f"fps=1,scale={size[0]}:{size[1]}", size, keyframes=True)):
        g = cv2.cvtColor(cv2.resize(f, (256, int(256 * size[1] / size[0]))), cv2.COLOR_RGB2GRAY)
        flow = -1.0  # unknown: first sample, or a repeated keyframe on the CPU path
        if prev is not None and not np.array_equal(prev, g):
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            flow = float(np.median(np.linalg.norm(fl, axis=2)) / g.shape[1])
        prev = g
        Image.fromarray(f).save(fdir / f"{i:05d}.jpg", quality=80)
        batch.append(f.copy())  # ffmpeg buffers are read-only; torch wants writable arrays
        idx.append({"t": float(i), "flow": flow, "bright": float(g.mean() / 255)})
        if len(batch) == 16:
            flush()
            if progress:
                progress(min(1.0, (i + 1) / max(info["duration"], 1)))
    if batch:
        flush()
    res = {k: np.array([r[k] for r in rows], dtype=np.float32) for k in rows[0]} if rows else {}
    if res:
        np.savez(cache, **res)
    return res


def turning(work):
    """Sideways shift between consecutive 1 fps samples as a signed share of the width: the
    median horizontal motion of tracked corners. Turning the camera moves them all together;
    walking straight ahead spreads them out around zero. Cached in <video>/turning.npy."""
    cache = work / "turning.npy"
    if cache.exists():
        return np.load(cache)
    paths = sorted((work / "frames").glob("*.jpg"))
    dx = np.zeros(len(paths), np.float32)
    prev = None
    for i, p in enumerate(paths):
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if prev is not None and g is not None:
            pts = cv2.goodFeaturesToTrack(prev, 400, 0.01, 8)
            if pts is not None:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(21, 21), maxLevel=4)
                ok = st.ravel() == 1 if nxt is not None else np.zeros(0, bool)
                if ok.sum() >= 30:
                    dx[i] = float(np.median((nxt - pts).reshape(-1, 2)[ok, 0]) / g.shape[1])
        prev = g
    np.save(cache, dx)
    return dx


def with_turning(c, work):
    """The coarse samples plus the turning series, when the 1 fps frames are there."""
    if (work / "frames").is_dir():
        dx = turning(work)
        c = dict(c)
        c["turn"] = np.resize(dx, len(c["t"])) if len(dx) else np.zeros_like(c["t"])
    return c


def per_sample(c):
    bad = np.zeros_like(c["t"], dtype=bool)
    for k, lim in BAD_LIMITS.items():
        bad |= c[k] > lim
    known = c["flow"] >= 0
    flow_out = known & ((c["flow"] < FLOW_BAND[0]) | (c["flow"] > FLOW_BAND[1]))
    jump = np.r_[False, np.abs(np.diff(c["bright"])) > JUMP]
    score = c["ground"] - c["sky"] - BAD_WEIGHT * bad - FLOW_WEIGHT * flow_out - JUMP_WEIGHT * jump
    return bad, flow_out, jump, score


def windows(c, shot_list, lengths_s=WINDOWS, top=TOP):
    bad, flow_out, jump, _ = per_sample(c)
    t = c["t"]
    # total heading change, smoothed over 5 s so walking sway does not count as turning
    turn = np.abs(np.convolve(c["turn"], np.ones(5) / 5, mode="same")) if "turn" in c else None
    cands = []
    for s0, s1 in shot_list:
        if s1 - s0 < MIN_SHOT:
            continue
        lengths = [L for L in lengths_s if L <= s1 - s0] or [s1 - s0]
        for L in lengths:
            for a in np.arange(s0, s1 - L + 1e-6, STEP):
                m = (t >= a) & (t < a + L)
                if m.sum() < 10:
                    continue
                known = c["flow"][m] >= 0
                tv = float(turn[m].sum()) if turn is not None else 0.0
                cands.append({
                    "start": float(a), "end": float(a + L), "turning": tv,
                    "score": float(c["ground"][m].mean() - c["sky"][m].mean() - BAD_WEIGHT * bad[m].mean()
                                   - FLOW_WEIGHT * flow_out[m].mean() - JUMP_WEIGHT * jump[m].mean()
                                   + TURN_WEIGHT * min(tv / TURN_FULL, 1.0)),
                    "ground": float(c["ground"][m].mean()), "sky": float(c["sky"][m].mean()),
                    "bad": float(bad[m].mean()), "flow_out": float(flow_out[m].mean()),
                    "jumps": int(jump[m].sum()), "horizon": float(c["horizon"][m].mean()),
                    "flow": float(np.median(c["flow"][m][known])) if known.any() else -1.0})
    cands.sort(key=lambda w: (w["score"], w["end"] - w["start"]), reverse=True)
    keep = []
    for w in cands:
        if all(w["end"] <= k["start"] or w["start"] >= k["end"] for k in keep):
            keep.append(w)
        if len(keep) == top:
            break
    keep.sort(key=lambda w: w["start"])
    for i, w in enumerate(keep, 1):
        w["id"] = i
    return keep


def b64(path, width=None):
    im = Image.open(path)
    if width:
        im.thumbnail((width, width))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=78)
    return base64.b64encode(buf.getvalue()).decode()


STYLE = """:root{--bg:#f4f3ef;--card:#fff;--ink:#222;--muted:#666;--line:#ddd;--accent:#2d5a3d;--win:rgba(45,90,61,.16);--warn:#8a4b00}
@media (prefers-color-scheme:dark){:root{--bg:#161816;--card:#202320;--ink:#e6e6e2;--muted:#9a9e98;--line:#353935;--accent:#7fb38f;--win:rgba(127,179,143,.2);--warn:#e0a860}}
*{box-sizing:border-box}body{font:14px/1.45 system-ui,sans-serif;margin:0;padding:16px;background:var(--bg);color:var(--ink)}
main{max-width:1200px;margin:0 auto}h1{font-size:18px;margin:0 0 4px}.muted{color:var(--muted)}a{color:var(--accent)}
section,article{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;margin:12px 0}
button{font:inherit;padding:3px 12px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);cursor:pointer}
.warn{color:var(--warn)}"""


def review_page(video, work, info, shot_list, c, wins, meta=None):
    _, _, _, score = per_sample(c)
    k = 5
    smooth = np.convolve(score, np.ones(k) / k, mode="same") if len(score) >= k else score
    dur = max(info["duration"], 1)
    W, H = 1000, 180
    lo, hi = min(-1.0, float(smooth.min())), max(0.6, float(smooth.max()))

    def y(v):
        return H - 10 - (v - lo) / (hi - lo) * (H - 20)

    def x(s):
        return s / dur * W

    pts = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in zip(c["t"], smooth))
    bands = "".join(f'<rect x="{x(w["start"]):.1f}" y="0" width="{x(w["end"]) - x(w["start"]):.1f}" height="{H}" '
                    f'class="win"/><text x="{x(w["start"]) + 3:.1f}" y="14" class="wl">{w["id"]}</text>' for w in wins)
    cuts = "".join(f'<line x1="{x(s):.1f}" x2="{x(s):.1f}" y1="0" y2="{H}" class="cut"/>' for s, _ in shot_list[1:])
    zero = f'<line x1="0" x2="{W}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="zero"/>'
    svg = (f'<svg viewBox="0 0 {W} {H}" class="curve" role="img" aria-label="score over time">{bands}{cuts}{zero}'
           f'<polyline points="{pts}" class="line"/></svg>')
    fdir = work / "frames"
    n = len(c["t"])
    strip = "".join(f'<figure><img src="data:image/jpeg;base64,{b64(fdir / f"{i:05d}.jpg", 160)}" alt="">'
                    f'<figcaption>{clock(i)}</figcaption></figure>' for i in range(0, n, 5))
    cards = []
    for w in wins:
        idx = np.linspace(w["start"], min(w["end"], n) - 1, 6).astype(int)
        imgs = "".join(f'<img src="data:image/jpeg;base64,{b64(fdir / f"{i:05d}.jpg")}" alt="">' for i in idx)
        flow = f"{w['flow']:.1%} of width/s" if w["flow"] >= 0 else "unknown"
        cards.append(
            f'<article class="w" data-id="{w["id"]}"><header><b>Window {w["id"]}</b> '
            f'{clock(w["start"])}–{clock(w["end"])} ({w["end"] - w["start"]:.0f} s) · score {w["score"]:+.2f} · '
            f'ground {w["ground"]:.0%} · sky {w["sky"]:.0%} · people/cars/buildings in {w["bad"]:.0%} of samples · '
            f'flow {flow}, outside steady walk {w["flow_out"]:.0%} · brightness jumps {w["jumps"]} · '
            f'horizon at {w["horizon"]:.0%} from the top · turning {w.get("turning", 0):.1f} widths'
            f'<span class="btns"><button data-v="approved">Approve</button><button data-v="rejected">Reject</button>'
            f'<span class="state"></span></span></header><div class="big">{imgs}</div></article>')
    m = meta or {}
    credit = ""
    if m:
        lic = m.get("licence") or "not stated"
        flag = "" if m.get("licence_ok") else ' <b class="warn">· not marked Creative Commons</b>'
        credit = (f'<p class="muted">{html.escape(m.get("title", ""))} by {html.escape(m.get("uploader") or "?")} · '
                  f'<a href="{html.escape(m.get("url", ""))}" target="_blank" rel="noopener">source</a> · '
                  f'licence: {html.escape(lic)}{flag}</p>')
    data = json.dumps({"video": str(video), "windows": [{k: w[k] for k in ("id", "start", "end", "score")} for w in wins]})
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Clip review</title><style>{STYLE}
.curve{{width:100%;height:auto}}.line{{fill:none;stroke:var(--accent);stroke-width:1.5}}.win{{fill:var(--win)}}.wl{{font-size:12px;fill:var(--ink)}}
.cut{{stroke:var(--muted);stroke-dasharray:3 3}}.zero{{stroke:var(--line)}}
.strip{{display:flex;gap:3px;overflow-x:auto}}.strip figure{{margin:0;flex:0 0 auto}}.strip img{{height:80px;display:block}}
figcaption{{font-size:10px;color:var(--muted)}}.big{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:6px;margin-top:8px}}
.big img{{width:100%;border-radius:4px}}.btns{{float:right}}.btns button{{margin-left:6px}}
article[data-state=approved]{{border-color:var(--accent)}}article[data-state=rejected]{{opacity:.55}}.state{{margin-left:8px;color:var(--accent)}}
</style></head><body><main>
<h1>{html.escape(Path(video).name)}</h1>{credit}
<p class="muted">{info["width"]}×{info["height"]} {info["codec"]} · {dur / 60:.1f} min · {len(shot_list)} shots,
{sum(1 for s, e in shot_list if e - s >= MIN_SHOT)} of them {MIN_SHOT:.0f} s or longer · {len(wins)} windows.
Curve: per-second score (ground − sky − 3 × people/cars/buildings − flow and brightness penalties), 5 s mean;
shaded = top windows, dashed = shot cuts.</p>
<section>{svg}</section>
<section><div class="strip">{strip}</div></section>
<section><label><input type="checkbox" id="combine"> Register the approved windows together (one COLMAP run,
exhaustive matching, at most {COMBINED_MAX} frames in total). Frames from different shots that show the same
ground join one capture; the others drop out.</label></section>
{''.join(cards) or '<section>No window: no shot of 15 s or longer.</section>'}
<p id="save" class="warn"></p>
</main><script>
const meta = {data};
const state = {{}};
async function save() {{
  const body = JSON.stringify({{video: meta.video, combine: document.getElementById("combine").checked,
    windows: meta.windows.map(w => ({{...w, status: state[w.id] || "pending"}}))}}, null, 1);
  try {{
    const r = await fetch("save", {{method: "POST", body}});
    if (!r.ok) throw new Error(r.status);
    document.getElementById("save").textContent = "approved.json saved";
  }} catch (e) {{
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([body], {{type: "application/json"}}));
    a.download = "approved.json"; a.textContent = "Download approved.json and put it next to this page";
    const p = document.getElementById("save"); p.textContent = ""; p.appendChild(a);
  }}
}}
document.getElementById("combine").onchange = save;
document.querySelectorAll("article.w").forEach(art => {{
  art.querySelectorAll("button").forEach(b => b.onclick = () => {{
    state[art.dataset.id] = b.dataset.v; art.dataset.state = b.dataset.v;
    art.querySelector(".state").textContent = b.dataset.v; save();
  }});
}});
</script></body></html>"""
    (work / "review.html").write_text(page, encoding="utf-8")


def skim(video, work, seg_holder, timings, progress=None, gate=None):
    """Shots, coarse pass, windows and the review page for one video file."""
    work.mkdir(parents=True, exist_ok=True)
    info = probe(video)
    t0 = time.time()
    sl = shots(video, work, gate)
    t1 = time.time()
    if not (work / "coarse.npz").exists() and seg_holder[0] is None:
        tl = time.time()
        seg_holder[0] = Segmenter()
        timings.add(stage="model_load", name=work.name, wall_s=round(time.time() - tl, 1))
        t1 = time.time()  # the one-time model load is logged on its own
    cached = (work / "coarse.npz").exists()
    c = coarse(video, work, seg_holder[0], info, progress)
    t2 = time.time()
    if not c:
        raise RuntimeError("no frames decoded")
    c = with_turning(c, work)
    wins = windows(c, sl)
    meta = json.loads((work / "meta.json").read_text()) if (work / "meta.json").exists() else None
    (work / "windows.json").write_text(json.dumps({"video": str(Path(video).resolve()), "info": info,
                                                    "shots": sl, "windows": wins}, indent=1))
    review_page(Path(video).resolve(), work, info, sl, c, wins, meta)
    if not cached:
        timings.add(stage="skim" if hw() else "skim_cpu", name=work.name, wall_s=round(t2 - t0, 1),
                    shots_s=round(t1 - t0, 1), coarse_s=round(t2 - t1, 1), video_s=round(info["duration"], 1),
                    height=info["height"], codec=info["codec"])
    return info, sl, wins


# ---------------------------------------------------------------- extraction

def sharpness(rgb):
    g = cv2.cvtColor(cv2.resize(rgb, (960, int(960 * rgb.shape[0] / rgb.shape[1]))), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def candidates(video, info, w, tmp, progress=None, gate=None):
    """The sharpest frame of every 1/3 s inside the window, saved at full resolution."""
    size = (info["width"], info["height"])
    paths, group, best = [], None, (-1.0, None)
    total = (w["end"] - w["start"]) * FPS

    def save():
        if best[1] is not None:
            p = tmp / f"c{group:05d}.jpg"
            Image.fromarray(best[1]).save(p, quality=95)
            paths.append(p)

    # frames arrive in order, so only the current group's best frame is held in memory
    for i, f in enumerate(frames(video, f"fps={FPS}", size, start=w["start"], length=w["end"] - w["start"])):
        g = int((i / FPS) // GROUP)
        if g != group:
            save()
            group, best = g, (-1.0, None)
        s = sharpness(f)
        if s > best[0]:
            best = (s, f.copy())
        if progress and i % 50 == 0:
            progress(min(1.0, i / total))
        if gate and i % 50 == 0:
            gate()
    save()
    return paths


def select(paths, move):
    """Keep a frame once tracked features moved a median `move` of the width since the last kept frame."""
    kept, ref, pts = [], None, None
    for p in paths:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(g, (960, int(960 * g.shape[0] / g.shape[1])))
        if ref is None:
            kept.append(p)
        else:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(ref, g, pts, None, winSize=(21, 21), maxLevel=4)
            ok = st.ravel() == 1 if nxt is not None else np.zeros(0, bool)
            if ok.sum() < 30:
                kept.append(p)  # tracking lost: the view changed a lot
            else:
                d = np.median(np.linalg.norm((nxt - pts).reshape(-1, 2)[ok], axis=1)) / g.shape[1]
                if d < move:
                    continue
                kept.append(p)
        ref = g
        pts = cv2.goodFeaturesToTrack(g, 800, 0.01, 8)
        if pts is None:
            ref = None
    return kept


def colmap(scene, threads, exhaustive=False):
    """Returns (registered count, mapper, registered image names)."""
    import pycolmap
    db = scene / "database.db"
    db.unlink(missing_ok=True)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV"
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = SIFT_MAX
    ext.num_threads = threads
    ext.use_gpu = False  # the pip build of pycolmap has no CUDA SIFT
    pycolmap.extract_features(db, scene / "images", camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=ext)
    if exhaustive:  # frames from different shots can only meet this way
        pairing = pycolmap.ExhaustivePairingOptions()
        if hasattr(pairing, "num_threads"):
            pairing.num_threads = threads
        pycolmap.match_exhaustive(db, pairing_options=pairing)
    else:
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = 10
        pairing.num_threads = threads
        pycolmap.match_sequential(db, pairing_options=pairing)
    work = scene / "colmap"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    recs, how = {}, "global (GLOMAP)"
    try:
        gopts = pycolmap.GlobalPipelineOptions()
        if hasattr(gopts, "num_threads"):
            gopts.num_threads = threads
        recs = pycolmap.global_mapping(db, scene / "images", work, options=gopts)
    except Exception as e:
        log(f"  global mapping failed ({e}); incremental instead")
    if not recs:
        how = "incremental"
        opts = pycolmap.IncrementalPipelineOptions()
        if hasattr(opts, "num_threads"):
            opts.num_threads = threads
        recs = pycolmap.incremental_mapping(db, scene / "images", work, options=opts)
    if not recs:
        return 0, how, []
    best = max(recs.values(), key=lambda r: r.num_reg_images())
    sparse = scene / "sparse" / "0"
    shutil.rmtree(scene / "sparse", ignore_errors=True)
    sparse.mkdir(parents=True)
    best.write(sparse)
    shutil.rmtree(work, ignore_errors=True)
    return best.num_reg_images(), how, [im.name for im in best.images.values()]


def link_scene(scene, data):
    """<data>/<name> -> the scene on D:, so ~/train.sh <name> works unchanged."""
    data.mkdir(parents=True, exist_ok=True)
    link = data / scene.name
    if link.is_symlink() or not link.exists():
        if link.is_symlink():
            link.unlink()
        link.symlink_to(scene, target_is_directory=True)
    return link


def keep_frames(paths, target):
    """Adapt the movement threshold until the kept count lands in `target`."""
    move, kept = MOVE, []
    for _ in range(8):
        kept = select(paths, move)
        if len(kept) < target[0] and move > 0.01:
            move *= 0.75
        elif len(kept) > target[1]:
            move *= 1.3
        else:
            break
    return kept, move


def extract_video(work, data, timings, progress=None, gate=None):
    """Every approved window of one video: frames, then COLMAP. With "combine" in
    approved.json, all approved windows go into one scene and one COLMAP run with
    exhaustive matching; frames that show the same ground register together and
    the rest drop out."""
    meta = json.loads((work / "windows.json").read_text())
    appr = json.loads((work / "approved.json").read_text())
    approved = [w for w in appr["windows"] if w.get("status") == "approved"]
    video, info = Path(meta["video"]), meta["info"]
    threads = max(1, (os.cpu_count() or 2) // 2)  # leave half the CPU free
    combine = bool(appr.get("combine")) and len(approved) > 1
    if combine:
        groups = [(f"{work.name}_combined", approved)]
    else:
        groups = [(f"{work.name}_w{w['id']}", [w]) for w in approved]
    per = max(30, COMBINED_MAX // max(len(approved), 1))
    target = (min(TARGET[0], per), per) if combine else TARGET
    results, done = [], 0
    for name, wins in groups:
        scene = work.parent / "scenes" / name
        if (scene / "sparse" / "0").exists():
            link_scene(scene, data)
            results.append({"name": name, "done": True})
            done += len(wins)
            continue
        t0 = time.time()
        images = scene / "images"
        shutil.rmtree(images, ignore_errors=True)
        images.mkdir(parents=True)
        counts, ncand = {}, 0
        for w in wins:
            tmp = work / f"cand_w{w['id']}"
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir()

            def part(f, k=done):
                if progress:
                    progress("extracting", (k + f) / len(approved))

            paths = candidates(video, info, w, tmp, part, gate)
            kept, move = keep_frames(paths, target)
            for i, p in enumerate(kept):
                shutil.move(str(p), images / (f"w{w['id']:02d}_{i:04d}.jpg" if combine else f"{i:05d}.jpg"))
            shutil.rmtree(tmp, ignore_errors=True)
            counts[w["id"]] = len(kept)
            ncand += len(paths)
            done += 1
        nframes = sum(counts.values())
        t1 = time.time()
        timings.add(stage="extract", name=name, wall_s=round(t1 - t0, 1),
                    video_s=round(sum(w["end"] - w["start"] for w in wins), 1), height=info["height"],
                    candidates=ncand, frames=nframes, combined=combine)
        if progress:
            progress("colmap", None)
        reg, how, names = colmap(scene, threads, exhaustive=combine)
        t2 = time.time()
        timings.add(stage="colmap_combined" if combine else "colmap", name=name, wall_s=round(t2 - t1, 1),
                    frames=nframes, registered=reg, mapper=how)
        link = link_scene(scene, data)
        res = {"name": name, "candidates": ncand, "frames": nframes, "registered": reg, "mapper": how,
               "scene": str(scene), "link": str(link)}
        detail = ""
        if combine:
            res["per_window"] = {wid: {"frames": n, "registered": sum(1 for x in names if x.startswith(f"w{wid:02d}_"))}
                                 for wid, n in counts.items()}
            detail = "; per window " + ", ".join(f"w{k}: {v['registered']}/{v['frames']}"
                                                 for k, v in res["per_window"].items())
        results.append(res)
        log(f"{name}: {ncand} sharp candidates, {nframes} kept, COLMAP {how}"
            f"{' exhaustive' if combine else ''}: {reg}/{nframes} registered ({reg / max(nframes, 1):.0%}){detail}; "
            f"frames {t1 - t0:.0f} s, COLMAP {t2 - t1:.0f} s -> {scene}")
    return results


# ---------------------------------------------------------------- queue

def parse_line(line):
    """URL [mm:ss-mm:ss] [name] -> dict, or None for blank and comment lines."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    parts = line.split()
    item = {"url": parts[0], "start": None, "end": None, "name": ""}
    rest = parts[1:]
    if rest and re.fullmatch(r"[\d:.]+-[\d:.]+", rest[0]):
        a, b = rest[0].split("-")
        item["start"], item["end"] = secs(a), secs(b)
        rest = rest[1:]
    item["name"] = " ".join(rest)
    return item


def slug(s):
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower()
    return s[:60] or "video"


class Queue:
    """Persistent queue of items; workers move each item through the stages."""

    def __init__(self, out, data):
        self.out, self.data = Path(out), Path(data)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "videos").mkdir(exist_ok=True)
        self.path = self.out / "queue.json"
        self.archive = self.out / "archive.json"
        self.lock = threading.RLock()
        self.items = json.loads(self.path.read_text()) if self.path.exists() else []
        for it in self.items:  # interrupted work starts again
            if it["status"] in ("downloading",):
                it["status"] = "queued"
            if it["status"] == "skimming":
                it["status"] = "downloaded"
            if it["status"] == "extracting":
                it["status"] = "approved"
        self.timings = Timings(self.out)
        self.seg = [None]
        self.wake = threading.Condition(self.lock)
        self.stop = None
        self.save()

    # -- pause: "downloads" holds the download workers, "processing" holds skim and extraction

    PAUSE_FILES = {"downloads": "PAUSE_DOWNLOADS", "processing": "PAUSE_PROCESSING"}

    def paused(self, kind):
        state = json.loads((self.out / "pause.json").read_text()) if (self.out / "pause.json").exists() else {}
        return bool(state.get(kind)) or (self.out / self.PAUSE_FILES[kind]).exists()

    def set_pause(self, kind, on):
        with self.lock:
            f = self.out / "pause.json"
            state = json.loads(f.read_text()) if f.exists() else {}
            state[kind] = bool(on)
            f.write_text(json.dumps(state))
            if not on:
                (self.out / self.PAUSE_FILES[kind]).unlink(missing_ok=True)
            self.wake.notify_all()

    def gate(self, kind, it=None):
        """Block while `kind` is paused; work in progress waits in place."""
        shown = False
        while self.paused(kind) and not (self.stop and self.stop.is_set()):
            if it is not None and not shown:
                self.update(it, stage="paused")
                shown = True
            time.sleep(1)
        if shown:
            self.update(it, stage="")

    def save(self):
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.items, indent=1))
            tmp.replace(self.path)

    def add(self, text):
        added = []
        with self.lock:
            for line in text.splitlines():
                it = parse_line(line)
                if not it:
                    continue
                key = f"{it['url']}|{it['start']}|{it['end']}"
                if any(x["key"] == key for x in self.items):
                    continue
                it.update({"id": len(self.items) + 1, "key": key, "status": "queued", "error": "",
                           "size_mb": 0, "eta_s": None, "progress": 0, "added": time.time()})
                self.items.append(it)
                added.append(it)
            self.save()
            self.wake.notify_all()
        return added

    def update(self, it, persist=True, **kw):
        with self.lock:
            it.update(kw)
            # progress-only updates are written at most once a second
            if persist or time.time() - getattr(self, "_saved", 0) > 1:
                self.save()
                self._saved = time.time()
            if persist:
                self.wake.notify_all()

    def take(self, status, new):
        with self.lock:
            for it in self.items:
                if it["status"] == status:
                    it["status"] = new
                    it["stage_t0"] = time.time()
                    self.save()
                    return it
        return None

    # -- stages

    def download(self, it):
        import yt_dlp
        archive = json.loads(self.archive.read_text()) if self.archive.exists() else {}
        if it["key"] in archive and Path(archive[it["key"]]["file"]).exists():
            a = archive[it["key"]]
            self.update(it, status="downloaded", file=a["file"], name=a["name"], progress=1, eta_s=0)
            return
        t0 = time.time()
        opts = {"format": FORMAT, "noplaylist": True, "quiet": True, "no_warnings": True,
                "continuedl": True, "retries": 10, "fragment_retries": 10, "noprogress": True}
        info0 = yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True}).extract_info(
            it["url"], download=False)
        name = slug(it["name"] or info0.get("title") or info0.get("id", "video"))
        if it["start"] is not None:
            name += f"_{int(it['start'])}-{int(it['end'])}"
            opts["download_ranges"] = yt_dlp.utils.download_range_func(
                None, [(max(0, it["start"] - PAD), it["end"] + PAD)])
        opts["outtmpl"] = str(self.out / "videos" / f"{name}.%(ext)s")

        def hook(d):
            if self.paused("downloads"):
                raise yt_dlp.utils.DownloadCancelled("paused")
            if d["status"] == "downloading":
                got = d.get("downloaded_bytes") or 0
                tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                self.update(it, persist=False, size_mb=round(got / 2**20, 1), eta_s=d.get("eta"),
                            progress=got / tot if tot else 0)

        opts["progress_hooks"] = [hook]
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(it["url"], download=True)
        except (yt_dlp.utils.DownloadCancelled, yt_dlp.utils.DownloadError) as e:
            if self.paused("downloads"):
                self.update(it, status="queued", eta_s=None, stage="paused")
                return
            raise
        files = [d.get("filepath") for d in info.get("requested_downloads", []) if d.get("filepath")]
        if not files or not Path(files[0]).exists():
            raise RuntimeError("yt-dlp reported no file")
        f = Path(files[0])
        codec = probe(f)["codec"]
        if codec == "av1":  # a host that does not report codecs can still serve AV1
            raise RuntimeError(f"{f.name} is AV1, which this GPU cannot decode; find a VP9/H.264 copy")
        lic = info.get("license") or info0.get("license") or ""
        meta = {"title": info.get("title"), "uploader": info.get("uploader") or info.get("channel"),
                "url": info.get("webpage_url") or it["url"], "licence": lic, "licence_ok": bool(CC.search(lic)),
                "duration": info.get("duration"), "range": [it["start"], it["end"]],
                "pad_s": PAD if it["start"] is not None else 0, "format": info.get("format"),
                "vcodec": info.get("vcodec"), "height": info.get("height"), "file": str(f),
                "downloaded": time.strftime("%Y-%m-%d %H:%M:%S")}
        work = self.out / name
        work.mkdir(exist_ok=True)
        (work / "meta.json").write_text(json.dumps(meta, indent=1))
        archive[it["key"]] = {"file": str(f), "name": name}
        self.archive.write_text(json.dumps(archive, indent=1))
        mb = f.stat().st_size / 2**20
        vid_s = probe(f)["duration"]
        self.timings.add(stage="download", name=name, wall_s=round(time.time() - t0, 1), mb=round(mb, 1),
                         video_s=round(vid_s, 1), height=info.get("height"), vcodec=info.get("vcodec"))
        self.update(it, status="downloaded", file=str(f), name=name, size_mb=round(mb, 1), progress=1, eta_s=0,
                    title=meta["title"], licence=lic, licence_ok=meta["licence_ok"], video_s=round(vid_s, 1),
                    vcodec=info.get("vcodec"), height=info.get("height"))
        if not meta["licence_ok"]:
            log(f"{name}: licence not marked Creative Commons ({lic or 'none stated'}); flagged")

    def skim(self, it):
        work = self.out / it["name"]
        rate = self.timings.rate("skim" if hw() else "skim_cpu")
        total = rate * (it.get("video_s") or 0)
        t0 = time.time()

        def progress(f):
            el = time.time() - t0
            eta = el / f - el if f > 0.02 else total - el
            self.update(it, persist=False, progress=f, eta_s=max(0, eta))

        self.update(it, eta_s=total, progress=0)
        info, sl, wins = skim(Path(it["file"]), work, self.seg, self.timings, progress,
                              gate=lambda: self.gate("processing", it))
        self.update(it, status="ready for review", shots=len(sl), long_shots=sum(1 for s, e in sl if e - s >= MIN_SHOT),
                    windows=len(wins), progress=1, eta_s=0, review=f"{it['name']}/review.html")

    def extract(self, it):
        work = self.out / it["name"]
        n = len([w for w in json.loads((work / "approved.json").read_text())["windows"] if w.get("status") == "approved"])
        vid = sum(w["end"] - w["start"] for w in json.loads((work / "approved.json").read_text())["windows"]
                  if w.get("status") == "approved")
        est = self.timings.rate("extract") * vid + self.timings.rate("colmap", "frames") * 300 * n
        t0 = time.time()

        def progress(stage, f):
            el = time.time() - t0
            self.update(it, persist=False, stage=stage, progress=f or it.get("progress", 0), eta_s=max(0, est - el))

        res = extract_video(work, self.data, self.timings, progress, gate=lambda: self.gate("processing", it))
        frames_kept = sum(r.get("frames", 0) for r in res)
        reg = sum(r.get("registered", 0) for r in res)
        self.update(it, status="registered" if reg else "extracted", results=res, frames=frames_kept,
                    registered=reg, progress=1, eta_s=0, stage="")

    def approved(self, name):
        with self.lock:
            for it in self.items:
                if it.get("name") == name and it["status"] in ("ready for review", "approved"):
                    a = json.loads((self.out / name / "approved.json").read_text())
                    n = sum(1 for w in a["windows"] if w.get("status") == "approved")
                    it.update(status="approved" if n else "ready for review", approved=n)
                    self.save()

    # -- workers

    def worker(self, status, busy, fn, stop, kind):
        while not stop.is_set():
            if self.paused(kind):
                with self.lock:
                    self.wake.wait(2)
                continue
            it = self.take(status, busy)
            if it is None:
                with self.lock:
                    self.wake.wait(2)
                continue
            try:
                fn(it)
            except Exception as e:
                log(f"{it.get('name') or it['url']}: {busy} failed: {type(e).__name__}: {e}")
                self.update(it, status="error", error=f"{busy}: {type(e).__name__}: {str(e)[:200]}", eta_s=None)

    def start(self, stop, extract=True):
        self.stop = stop
        ts = [threading.Thread(target=self.worker, args=("queued", "downloading", self.download, stop, "downloads"),
                               daemon=True) for _ in range(DOWNLOADS)]
        ts.append(threading.Thread(target=self.worker, args=("downloaded", "skimming", self.skim, stop, "processing"),
                                   daemon=True))
        if extract:
            ts.append(threading.Thread(target=self.worker,
                                       args=("extract requested", "extracting", self.extract, stop, "processing"),
                                       daemon=True))
        for t in ts:
            t.start()
        return ts

    def summary(self):
        for it in self.items:
            log(f"{it.get('name') or it['url']}: {it['status']} · shots {it.get('shots', '-')} "
                f"({it.get('long_shots', '-')} ≥ 40 s) · windows {it.get('windows', '-')} · approved "
                f"{it.get('approved', '-')} · frames {it.get('frames', '-')} · registered {it.get('registered', '-')}"
                + (f" · {it['error']}" if it.get("error") else "")
                + ("" if it.get("licence_ok", True) else " · LICENCE NOT CC"))


QUEUE_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Clip miner</title><style>%STYLE%
textarea{width:100%;min-height:110px;font:13px ui-monospace,Consolas,monospace;padding:8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-top:1px solid var(--line);padding:5px 6px;text-align:left;vertical-align:top}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;min-width:80px}.bar i{display:block;height:100%;background:var(--accent)}
.err{color:var(--warn);font-size:12px}.wrap{overflow-x:auto}
</style></head><body><main>
<h1>Clip miner</h1>
<p class="muted">Output folder: <b id="outdir"></b> · <span id="free"></span></p>
<p><button id="p-downloads" data-kind="downloads"></button> <button id="p-processing" data-kind="processing"></button>
<span class="muted">Paused downloads go back to the queue and resume from their partial file; paused skimming and
extraction wait in place (a COLMAP step finishes first).</span></p>
<section><p class="muted">One line per item: <code>URL [mm:ss-mm:ss] [name]</code>. A range downloads only that part plus 5 s each side.
YouTube, Internet Archive and Wikimedia Commons links work. Anything not marked Creative Commons is flagged.</p>
<textarea id="lines" placeholder="https://www.youtube.com/watch?v=... 12:30-15:00 scree-traverse"></textarea>
<p><button id="add">Add to queue</button> <span id="msg" class="muted"></span></p></section>
<section class="wrap"><table><thead><tr><th>#</th><th>Item</th><th>Status</th><th>Progress</th><th>ETA</th><th>Size</th>
<th>Result</th><th></th></tr></thead><tbody id="rows"></tbody></table></section>
<section id="speeds" class="muted"></section>
</main><script>
const fmt = s => s == null ? "–" : (s >= 3600 ? Math.floor(s/3600)+":"+String(Math.floor(s%3600/60)).padStart(2,"0")+":"+String(Math.floor(s%60)).padStart(2,"0") : Math.floor(s/60)+":"+String(Math.floor(s%60)).padStart(2,"0"));
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
async function refresh() {
  const r = await fetch("api/queue"); const d = await r.json();
  document.getElementById("rows").innerHTML = d.items.map(it => {
    const label = esc(it.title || it.name || it.url) + (it.start != null ? ` <span class="muted">[${fmt(it.start)}–${fmt(it.end)}]</span>` : "");
    const res = [it.windows != null ? `${it.windows} windows` : "", it.approved ? `${it.approved} approved` : "",
                 it.frames ? `${it.frames} frames` : "", it.registered != null && it.frames ? `${Math.round(100*it.registered/it.frames)}% registered` : ""].filter(Boolean).join(" · ");
    const link = it.review ? `<a href="${esc(it.review)}" target="_blank">review</a>` : "";
    const btn = it.status === "approved" ? `<button data-x="${it.id}">extract</button>` : "";
    const flag = it.licence_ok === false ? `<div class="err">licence not marked Creative Commons: ${esc(it.licence || "none stated")}</div>` : "";
    return `<tr><td>${it.id}</td><td>${label}<div class="muted" style="font-size:11px">${esc(it.url)}</div>${flag}${it.error ? `<div class="err">${esc(it.error)}</div>` : ""}</td>
      <td>${esc(it.status)}${it.stage ? " · " + esc(it.stage) : ""}</td><td><div class="bar"><i style="width:${Math.round(100*(it.progress||0))}%"></i></div></td>
      <td>${fmt(it.eta_s)}</td><td>${it.size_mb ? it.size_mb + " MB" : ""}</td><td>${res}</td><td>${link} ${btn}</td></tr>`;
  }).join("");
  document.querySelectorAll("button[data-x]").forEach(b => b.onclick = async () => { await fetch("api/extract/" + b.dataset.x, {method: "POST"}); refresh(); });
  document.getElementById("speeds").textContent = d.speeds;
  document.getElementById("outdir").textContent = d.out;
  for (const k of ["downloads", "processing"]) {
    const b = document.getElementById("p-" + k);
    b.textContent = (d.paused[k] ? "Resume " : "Pause ") + k; b.dataset.on = d.paused[k] ? "1" : "";
  }
  document.getElementById("free").textContent = d.free;
}
document.getElementById("add").onclick = async () => {
  const t = document.getElementById("lines").value;
  const r = await fetch("api/add", {method: "POST", body: t}); const d = await r.json();
  document.getElementById("msg").textContent = `${d.added} added`; document.getElementById("lines").value = ""; refresh();
};
for (const k of ["downloads", "processing"]) document.getElementById("p-" + k).onclick = async e => {
  await fetch("api/pause", {method: "POST", body: JSON.stringify({kind: k, on: !e.target.dataset.on})}); refresh();
};
refresh(); setInterval(refresh, 2000);
</script></body></html>"""


def speeds(timings):
    rows = timings.rows()
    parts = []
    for stage, unit in [("download", "mb"), ("skim", "video_s"), ("skim_cpu", "video_s"), ("extract", "video_s"),
                        ("colmap", "frames")]:
        rs = [r for r in rows if r["stage"] == stage and r.get(unit)]
        if not rs:
            continue
        wall, amount = sum(r["wall_s"] for r in rs), sum(r[unit] for r in rs)
        if stage == "download":
            parts.append(f"download {amount / wall:.1f} MB/s over {len(rs)}")
        elif stage == "colmap":
            parts.append(f"COLMAP {wall / amount * 300 / 60:.1f} min per 300 frames")
        elif stage == "extract":
            parts.append(f"extraction {wall / amount * 120 / 60:.1f} min per 2-min window")
        else:
            parts.append(f"{stage} {wall / amount * 3600 / 60:.1f} min per video hour")
    return "Measured: " + (" · ".join(parts) if parts else "nothing yet")


def shown(path):
    """A WSL path the way Windows shows it: /mnt/d/x becomes D: with backslashes."""
    m = re.match(r"/mnt/([a-z])(/.*)?$", str(path))
    return f"{m.group(1).upper()}:{(m.group(2) or '/').replace('/', chr(92))}" if m else str(path)


def serve(args):
    q = Queue(Path(os.path.expanduser(args.out)), Path(os.path.expanduser(args.data)))
    stop = threading.Event()
    q.start(stop)
    out = q.out.resolve()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(out), **kw)

        def reply(self, code, body=b"", ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self.reply(200, QUEUE_PAGE.replace("%STYLE%", STYLE).encode(), "text/html; charset=utf-8")
            if self.path == "/api/queue":
                du = shutil.disk_usage(out)
                with q.lock:
                    body = json.dumps({"items": q.items, "speeds": speeds(q.timings), "out": shown(out),
                                       "paused": {k: q.paused(k) for k in q.PAUSE_FILES},
                                       "free": f"{du.free / 2**30:.0f} GB free of {du.total / 2**30:.0f} GB"})
                return self.reply(200, body.encode())
            return super().do_GET()

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            path = urllib.parse.unquote(self.path)
            if path == "/api/add":
                return self.reply(200, json.dumps({"added": len(q.add(body.decode("utf-8", "replace")))}).encode())
            if path == "/api/pause":
                d = json.loads(body)
                if d.get("kind") in q.PAUSE_FILES:
                    q.set_pause(d["kind"], d.get("on"))
                return self.reply(204)
            m = re.fullmatch(r"/api/extract/(\d+)", path)
            if m:
                with q.lock:
                    for it in q.items:
                        if it["id"] == int(m.group(1)) and it["status"] == "approved":
                            q.update(it, status="extract requested")
                return self.reply(204)
            parts = Path(path.strip("/")).parts
            if len(parts) == 2 and parts[1] == "save" and (out / parts[0] / "windows.json").exists():
                json.loads(body)  # only JSON is written
                (out / parts[0] / "approved.json").write_bytes(body)
                q.approved(parts[0])
                return self.reply(204)
            self.send_error(404)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    log(f"clip miner on http://localhost:{args.port}/  (output in {shown(out)}); Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        srv.server_close()
        q.summary()


def run(args):
    q = Queue(Path(os.path.expanduser(args.out)), Path(os.path.expanduser(args.data)))
    added = q.add(Path(args.queue).read_text(encoding="utf-8"))
    log(f"{len(added)} new items; {len(q.items)} in the queue")
    stop = threading.Event()
    q.start(stop, extract=False)
    t0 = time.time()
    try:
        while True:
            with q.lock:
                busy = [it for it in q.items if it["status"] in ("queued", "downloading", "downloaded", "skimming")]
            if not busy:
                break
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    stop.set()
    log(f"queue done in {clock(time.time() - t0)}; review the pages, then run `extract`")
    q.summary()
    log(speeds(q.timings))


def scan(args):
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    timings, seg = Timings(out), [None]
    for v in sorted(p for p in Path(args.videos).iterdir() if p.suffix.lower() in VIDEO_EXT):
        t0 = time.time()
        info, sl, wins = skim(v, out / v.stem, seg, timings)
        scores = ", ".join("%+.2f" % w["score"] for w in wins)
        log(f"{v.name}: {len(sl)} shots ({sum(1 for s, e in sl if e - s >= MIN_SHOT)} ≥ {MIN_SHOT:.0f} s), "
            f"{len(wins)} windows [{scores}] ({time.time() - t0:.0f} s) -> {out / v.stem / 'review.html'}")


def rewindow(args):
    """Recompute windows and review pages from cached shots and coarse passes."""
    out = Path(os.path.expanduser(args.out))
    names = args.names or [p.parent.name for p in sorted(out.glob("*/coarse.npz"))]
    for name in names:
        work = out / name
        if not (work / "coarse.npz").exists() or not (work / "shots.json").exists():
            log(f"{name}: not skimmed yet, skipped")
            continue
        wj = json.loads((work / "windows.json").read_text())
        c = with_turning(dict(np.load(work / "coarse.npz")), work)
        sl = json.loads((work / "shots.json").read_text())
        wins = windows(c, sl)
        wj["windows"] = wins
        (work / "windows.json").write_text(json.dumps(wj, indent=1))
        meta = json.loads((work / "meta.json").read_text()) if (work / "meta.json").exists() else None
        review_page(Path(wj["video"]), work, wj["info"], sl, c, wins, meta)
        if (work / "approved.json").exists():  # window ids changed; the old choices are kept aside
            (work / "approved.json").replace(work / "approved.before-rewindow.json")
        long_shots = sum(1 for a, b in sl if b - a >= MIN_SHOT)
        log(f"{name}: {len(sl)} shots ({long_shots} ≥ {MIN_SHOT:.0f} s), {len(wins)} windows "
            f"[{', '.join('%+.2f' % w['score'] for w in wins)}]")
        qf = out / "queue.json"
        if qf.exists():
            items = json.loads(qf.read_text())
            for it in items:
                if it.get("name") == name and it["status"] in ("ready for review", "approved"):
                    it.update(status="ready for review", windows=len(wins), long_shots=long_shots, approved=0)
            qf.write_text(json.dumps(items, indent=1))


def extract(args):
    out = Path(os.path.expanduser(args.out))
    data = Path(os.path.expanduser(args.data))
    timings = Timings(out)
    for wj in sorted(out.glob("*/windows.json")):
        if not (wj.parent / "approved.json").exists():
            log(f"{wj.parent.name}: no approved.json, skipped")
            continue
        extract_video(wj.parent, data, timings)
    log(speeds(timings))


def timings_cmd(args):
    t = Timings(Path(os.path.expanduser(args.out)))
    log(speeds(t))
    exp = {"skim": "3–6 min per 4K hour (NVDEC)", "skim_cpu": "15–30 min per hour",
           "extract": "3–5 min per 2-min window", "colmap": "10–20 min per 300 frames"}
    for stage, text in exp.items():
        rs = [r for r in t.rows() if r["stage"] == stage]
        if rs:
            log(f"  {stage}: {len(rs)} runs; expected {text}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "run", "scan", "rewindow", "extract", "timings"):
        p = sub.add_parser(name)
        if name == "rewindow":
            p.add_argument("names", nargs="*", help="video folders; all skimmed ones when omitted")
        if name == "run":
            p.add_argument("queue")
        if name == "scan":
            p.add_argument("videos")
        p.add_argument("--out", default=DEFAULT_OUT)
        p.add_argument("--data", default="~/data")
        if name == "serve":
            p.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    {"serve": serve, "run": run, "scan": scan, "rewindow": rewindow, "extract": extract,
     "timings": timings_cmd}[args.cmd](args)


if __name__ == "__main__":
    main()
