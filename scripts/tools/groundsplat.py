"""Skimmed walking video -> ground-only Gaussian splat, ready for the Wang tile build.
Unattended; runs in WSL with the gsplat environment (~/gs/bin/python).

    python groundsplat.py run VIDEO|JOB [...] [--windows N] [--out DIR]
    python groundsplat.py import NAME COLMAP_DIR [--images images_2] [--keep 1.0]
    python groundsplat.py photos NAME PHOTO_DIR [--cam-m 40] [--block-m 30 [--block-on PHOTO]] [--factor 1]
    python groundsplat.py status [--out DIR]

VIDEO is a folder under DIR that clipminer has skimmed (coarse.npz, shots.json,
frames/). Each picked window becomes a job in DIR/ground/<video>_g<k>/.
import turns an existing COLMAP scene (a photo set made for reconstruction)
into job NAME with frames and COLMAP done; run NAME then trains it. Two
workers run side by side: prep (CPU) and train (GPU), so one video registers
while the previous one trains. A job that fails is marked and skipped; a rerun
continues every job from its last finished stage.

pick     best windows by clipminer's score, turning bonus included; 60 s
         (45/30 s when shots are shorter); videos under 1080 lines are skipped
frames   full-rate decode of the window, the sharpest frame (variance of
         Laplacian) of every 1/5 s, full resolution
colmap   single OPENCV camera, SIFT at 1600 px, sequential matching (overlap
         15) with vocabulary-tree loop detection, so a switchback that comes
         back over the same ground is matched; GLOMAP, incremental fallback;
         at least 70% of frames must register
ground   frames cut to the band below the horizon (window's mean horizon plus
         8% of the height, keeping 40-70% of the frame), principal point
         shifted; sparse points kept within 10 m of the path and between 2
         camera heights below and half a camera height above it
train    gsplat 3DGS MCMC, 1M splats, data factor 2, SH 0, anti-needle loss
         (long/middle axis over 6, long axis over 5 cm), 30k steps; frames 0
         and n/2 held out; "antialiased": true in job.json trains (and renders)
         with gsplat's antialiased mode, "pose_opt": true refines the training
         cameras' poses as it trains
finish   cull: largest axis over 0.5 m, outside -1..+1.5 m of the local
         ground, over 10 m from the path, or inside fewer than 3 training
         images; metrics, eye-height and top-down renders, held-out frame
         against its render; export <job>_wang.ply in metres, +z up, ground
         at z = 0, path along +x; DIR/ground/index.html lists every job

Metres assume the camera was 1.6 m above the ground (one moving camera has no
absolute scale). Training needs gsplat's simple_trainer.py with the needle
flags and ground_reg.py (scripts/tools/gsplat_patch/).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clipminer as cm  # noqa: E402

GSPLAT = Path.home() / "gsplat" / "examples"
sys.path.insert(0, str(GSPLAT))
if Path("/etc/ssl/certs/ca-certificates.crt").exists():
    # COLMAP downloads its vocabulary tree on first use
    os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")

WIN_LENGTHS = (60, 45, 30)
MIN_HEIGHT = 1080
PER_S = 5
SIFT_MAX = 1600
OVERLAP = 15
LOOP_PERIOD, LOOP_IMAGES = 10, 30
SPATIAL_NEIGHBOURS = 40
MAX_CROP_SIDE = 1800
MIN_REGISTERED = 0.7
CAM_M = 1.6
RADIUS_M = 10.0
HORIZON_MARGIN = 0.08
KEEP_RANGE = (0.40, 0.70)
STEPS = 30_000
CAP = 1_000_000
NEEDLE_LAMBDA, NEEDLE_RATIO, LEN_LAMBDA, LEN_M = 0.01, 6.0, 0.01, 0.05
MAX_SPLAT_M = 0.5
BAND_M = (-1.0, 1.5)
MIN_CAMS = 3
VIEW_W, VIEW_H = 1280, 720
EYE_M, TOP_M, AHEAD_M = 1.5, 3.0, 4.0
STAGES = ["picked", "frames", "colmap", "ground", "train", "finish"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def images_in(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def cy_index(cam):
    """Position of cy in COLMAP's parameter list: f, cx, cy for the one-focal models, else fx, fy, cx, cy."""
    return 2 if cam.model.name.startswith(("SIMPLE_", "RADIAL")) else 3


# ---------------------------------------------------------------- jobs

class Job:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.file = self.dir / "job.json"
        self.d = json.loads(self.file.read_text()) if self.file.exists() else {}

    @property
    def name(self):
        return self.dir.name

    def save(self, **kw):
        self.d.update(kw)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps(self.d, indent=1))

    def done(self, stage):
        return stage in self.d.get("done", [])

    def mark(self, stage, **kw):
        self.save(done=self.d.get("done", []) + [stage], **kw)

    @property
    def failed(self):
        return bool(self.d.get("error"))

    def run(self, stage, fn):
        if self.done(stage) or self.failed:
            return
        t0 = time.time()
        log(f"{self.name}: {stage}")
        try:
            info = fn(self) or {}
        except Exception as e:
            self.save(error=f"{stage}: {e}")
            log(f"{self.name}: {stage} failed: {e}")
            (self.dir / "error.txt").write_text(traceback.format_exc())
            return
        self.mark(stage, **{f"{stage}_s": round(time.time() - t0), **info})
        log(f"{self.name}: {stage} done in {time.time() - t0:.0f} s")


def pick(out, video, n):
    """Jobs for the `n` best windows of one skimmed video."""
    work = out / video
    meta = json.loads((work / "windows.json").read_text())
    info = meta["info"]
    if info["height"] < MIN_HEIGHT:
        log(f"{video}: {info['width']}x{info['height']}, under {MIN_HEIGHT} lines; skipped")
        return []
    c = cm.with_turning(dict(np.load(work / "coarse.npz")), work)
    shots = json.loads((work / "shots.json").read_text())
    wins = []
    for L in WIN_LENGTHS:                           # the longest length that fits wins over a higher score
        wins = [w for w in cm.windows(c, shots, (L,), top=3 * n) if w["end"] - w["start"] >= L - 1e-6]
        if wins:
            break
    wins = sorted(wins, key=lambda w: -w["score"])[:n]
    jobs = []
    for k, w in enumerate(wins, 1):
        job = Job(out / "ground" / f"{video}_g{k}")
        if not job.d:
            job.save(video=video, video_file=meta["video"], info=info, window=w, done=["picked"])
            log(f"{job.name}: {cm.clock(w['start'])}-{cm.clock(w['end'])} score {w['score']:+.2f} "
                f"ground {w['ground']:.0%} sky {w['sky']:.0%} turning {w['turning']:.1f} widths")
        jobs.append(job)
    if not wins:
        log(f"{video}: no window (no shot of {WIN_LENGTHS[-1]} s or longer)")
    return jobs


def import_scene(out, name, src, images="images", keep=1.0):
    """A job from an existing COLMAP scene (SRC/<images>, SRC/sparse/0), for photo sets made for
    reconstruction: frames and COLMAP count as done, intrinsics follow the image folder used."""
    import pycolmap
    src = Path(src).resolve()
    job = Job(out / "ground" / name)
    if job.d:
        return job
    full = job.dir / "full"
    full.mkdir(parents=True, exist_ok=True)
    (full / "images").symlink_to(src / images, target_is_directory=True)
    rec = pycolmap.Reconstruction(str(src / "sparse" / "0"))
    w, h = Image.open(images_in(src / images)[0]).size
    for cam in rec.cameras.values():
        s = w / cam.width
        if abs(s - 1) > 1e-6:
            p = np.array(cam.params, dtype=float)
            p[: cy_index(cam) + 1] *= s               # focal(s) and principal point
            cam.params, cam.width, cam.height = p, w, h
    (full / "sparse" / "0").mkdir(parents=True)
    rec.write(str(full / "sparse" / "0"))
    job.save(video=name, source=str(src), images=images, window={"horizon": 0.0, "keep": keep},
             done=["picked", "frames", "colmap"], registered=rec.num_reg_images(), mapper="imported")
    log(f"{name}: imported {rec.num_reg_images()} posed images from {src / images} ({w}x{h})")
    return job


def photo_job(out, name, folder, cam_m=None, radius_m=4.0, block_m=None, factor=2, block_on=None, block_rise_m=None,
              block_min_share=None, block_offset_m=None, block_margin=None, pose_opt=True,
              sequential=False, keep=1.0):
    """A job from a folder of photos with GPS (a drone survey looking down): COLMAP with
    spatial matching, up from the ground plane, scale from the flight height. `cam_m`
    defaults to the median DJI RelativeAltitude in the photos' XMP. With `block_m`, every photo
    is cut down to the square block of that size under the middle of the survey, or under the
    photo named `block_on` (dense enough for close-up tiles), moved by `block_offset_m` (dx, dy
    along its sides), reaching `block_rise_m` (2 m) above and below the ground, keeping photos
    that show `block_min_share` (0.4) of it, each cropped `block_margin` wider than the block;
    `factor` 1 trains at the photos' full resolution. With `sequential` the folder is a video's
    frames in time order with no GPS (a walk filmed by hand): sequential matching with loop
    detection, up from the cameras' image-up, `cam_m` the camera height (1.6 m if not given), and
    only the bottom `keep` of each frame trained. `pose_opt` (on for photo jobs) refines the
    training cameras' poses as it trains: on a 5 m survey block it took held-out LPIPS from 0.30
    to 0.16 and cleared the haze seen from new low angles."""
    import re
    job = Job(out / "ground" / name)
    if job.d:
        return job
    photos = images_in(folder)
    if sequential and cam_m is None:
        cam_m = CAM_M
    if cam_m is None:
        alts = []
        for p in photos:
            with open(p, "rb") as f:
                m = re.search(rb'RelativeAltitude="([+-]?[\d.]+)"', f.read(131072))
            if m:
                alts.append(float(m.group(1)))
        if not alts:
            raise SystemExit("no flight height in the photos; pass --cam-m")
        cam_m = float(np.median(alts))
    full = job.dir / "full"
    full.mkdir(parents=True, exist_ok=True)
    (full / "images").symlink_to(Path(folder).resolve(), target_is_directory=True)
    job.save(video=name, source=str(Path(folder).resolve()), window={"horizon": 0.0, "keep": keep if sequential else 1.0},
             matcher="sequential" if sequential else "spatial", up_from=None if sequential else "plane", cam_m=cam_m, radius_m=radius_m, block_m=block_m,
             block_on=block_on, block_rise_m=block_rise_m, block_min_share=block_min_share,
             block_offset_m=block_offset_m, block_margin=block_margin, pose_opt=pose_opt, factor=factor,
             done=["picked", "frames"])
    log(f"{name}: {len(photos)} photos, camera {cam_m:.1f} m above the ground, crop {radius_m:g} m")
    return job


# ---------------------------------------------------------------- prep stages

def stage_frames(job):
    w, info = job.d["window"], job.d["info"]
    fps = info.get("fps") or 30.0
    img = job.dir / "full" / "images"
    shutil.rmtree(job.dir / "full", ignore_errors=True)
    img.mkdir(parents=True)
    kept, group, best = [], None, (-1.0, None, -1)

    def save():
        if best[1] is not None:
            Image.fromarray(best[1]).save(img / f"{len(kept):05d}.jpg", quality=95)
            kept.append({"frame": best[2], "t": w["start"] + best[2] / fps})

    n = 0
    for i, f in enumerate(cm.frames(Path(job.d["video_file"]), "null", (info["width"], info["height"]),
                                    start=w["start"], length=w["end"] - w["start"])):
        g = int(i / fps * PER_S)
        if g != group:
            save()
            group, best = g, (-1.0, None, -1)
        s = cm.sharpness(f)
        if s > best[0]:
            best = (s, f.copy(), i)
        n = i + 1
    save()
    (job.dir / "full" / "frames.json").write_text(json.dumps({"fps": fps, "kept": kept}))
    return {"decoded": n, "frames": len(kept)}


def colmap(full, threads, matcher="sequential", sfm=None):
    """Registered count, mapper and mean reprojection error (pixels of the full photos); the
    model goes to <full>/sparse/0. `matcher`: sequential (video frames, with loop detection) or
    spatial (photos with GPS, e.g. a drone survey). `sfm` overrides the defaults: sift_max (long
    side the features are found at, SIFT_MAX), max_features, first_octave (COLMAP's -1 upsamples
    2x first), extract_threads (full-size photos need several GB per thread), mapper ("global", falling back to incremental, or
    "incremental"), final_ba (a last bundle adjustment that also refines focal length,
    distortion and principal point)."""
    import pycolmap
    sfm = sfm or {}
    db = full / "database.db"
    db.unlink(missing_ok=True)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV"
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = sfm.get("sift_max", SIFT_MAX)
    if sfm.get("max_features"):
        ext.sift.max_num_features = sfm["max_features"]
    if "first_octave" in sfm:                         # 0: no 2x upsampling first (a quarter of the memory)
        ext.sift.first_octave = sfm["first_octave"]
    ext.num_threads = sfm.get("extract_threads", threads)
    ext.use_gpu = False
    pycolmap.extract_features(db, full / "images", camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=ext)
    if matcher == "spatial":
        pairing = pycolmap.SpatialPairingOptions()     # neighbours by the GPS in each photo's EXIF
        pairing.max_num_neighbors = SPATIAL_NEIGHBOURS
        pairing.num_threads = threads
        pycolmap.match_spatial(db, pairing_options=pairing)
    else:
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = OVERLAP
        pairing.loop_detection = True
        pairing.loop_detection_period = LOOP_PERIOD
        pairing.loop_detection_num_images = LOOP_IMAGES
        pairing.num_threads = threads
        pycolmap.match_sequential(db, pairing_options=pairing)
    work = full / "colmap"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    recs, how = {}, "global"
    if sfm.get("mapper", "global") == "global":
        try:
            gopts = pycolmap.GlobalPipelineOptions()
            if hasattr(gopts, "num_threads"):
                gopts.num_threads = threads
            recs = pycolmap.global_mapping(db, full / "images", work, options=gopts)
        except Exception as e:
            log(f"  global mapping failed ({e}); incremental instead")
    if not recs:
        how = "incremental"
        opts = pycolmap.IncrementalPipelineOptions()
        opts.num_threads = threads
        recs = pycolmap.incremental_mapping(db, full / "images", work, options=opts)
    shutil.rmtree(full / "sparse", ignore_errors=True)
    if not recs:
        return 0, how, None
    best = max(recs.values(), key=lambda r: r.num_reg_images())
    if sfm.get("final_ba"):
        ba = pycolmap.BundleAdjustmentOptions()
        ba.refine_focal_length = ba.refine_extra_params = ba.refine_principal_point = True
        pycolmap.bundle_adjustment(best, ba)
        how += " + final BA"
    (full / "sparse" / "0").mkdir(parents=True)
    best.write(str(full / "sparse" / "0"))
    shutil.rmtree(work, ignore_errors=True)
    return best.num_reg_images(), how, best.compute_mean_reprojection_error()


def stage_colmap(job):
    # its own process: pycolmap may hold the GIL for minutes, and the train worker shares this one
    full = job.dir / "full"
    r = subprocess.run([sys.executable, __file__, "_colmap", str(full), job.d.get("matcher", "sequential"),
                        json.dumps(job.d.get("sfm") or {})], capture_output=True, text=True)
    (job.dir / "colmap.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not (full / "sparse" / "0").exists():
        raise RuntimeError(f"COLMAP failed (see {job.dir / 'colmap.log'})")
    res = json.loads(r.stdout.strip().splitlines()[-1])
    n = len(images_in(full / "images"))
    if res["registered"] < MIN_REGISTERED * n:
        raise RuntimeError(f"only {res['registered']}/{n} frames registered")
    return {"registered": res["registered"], "mapper": res["mapper"], "reproj_px": res.get("reproj_px")}


def plane_up(pts, cams, rng=np.random.default_rng(0)):
    """Normal of the dominant plane of the sparse points (RANSAC), turned towards the cameras."""
    tol = 0.01 * float(np.ptp(pts, axis=0).max())
    best, normal = -1, None
    for _ in range(1000):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        k = int((np.abs((pts - a) @ n) < tol).sum())
        if k > best:
            best, normal = k, n
    return normal if (cams.mean(0) - pts.mean(0)) @ normal > 0 else -normal


def ground_frame(rec, plane=False, known_h=None):
    """Up vector, camera centres in time order, camera height (COLMAP units) and path length.
    Up is the mean image-up of the cameras (walking footage), or with `plane` the normal of
    the ground plane: a camera looking straight down has its image-up along the ground."""
    cams, ups = [], []
    for im in sorted(rec.images.values(), key=lambda im: im.name):
        R = im.cam_from_world().rotation.matrix()
        cams.append(im.projection_center())
        ups.append(R.T @ np.array([0.0, -1.0, 0.0]))   # image up in world coordinates
    cams = np.array(cams)
    pts = np.array([p.xyz for p in rec.points3D.values()])
    if plane:
        up = plane_up(pts, cams)
        return cams, up, float(np.median((cams - np.median(pts, axis=0)) @ up)), \
            float(np.sum(np.linalg.norm(np.diff(cams, axis=0), axis=1)))
    up = np.mean(ups, axis=0)
    up /= np.linalg.norm(up)
    path = float(np.sum(np.linalg.norm(np.diff(cams, axis=0), axis=1)))
    d0 = max(path * 0.08, 1e-6)
    heights = []
    for c in cams[:: max(1, len(cams) // 30)]:
        v = pts - c
        rel = v @ up
        hor = np.linalg.norm(v - np.outer(rel, up), axis=1)
        below = rel[(hor < d0) & (rel < 0)]
        if len(below) > 20:
            heights.append(-np.median(below))
    if not heights and known_h:
        heights = [known_h]
    if not heights:
        raise RuntimeError("no ground points under the camera path")
    return cams, up, float(np.median(heights)), path


def block_views(rec, up, unit_m, block_m, on=None, rise_m=2.0, min_share=0.4, offset_m=None, margin=0.0):
    """The block and the photos that show it, without writing anything: (geometry, views), each
    view (image, OPENCV params, share of the block inside the frame, crop box x0, y0, x1, y1).
    See block_crop for the arguments."""
    pts = np.array([p.xyz for p in rec.points3D.values()])
    cams = np.array([im.projection_center() for im in rec.images.values()])
    base = lambda x: x - np.outer(x @ up, up)
    ground_h = float(np.median(pts @ up))
    if on is None:
        anchor = min(rec.images.values(), key=lambda i: i.name)
        centre = np.median(base(cams), axis=0) + ground_h * up    # the ground under the middle of the photos
    else:
        anchor = next((im for im in rec.images.values() if im.name == on), None)
        if anchor is None:
            raise RuntimeError(f"no registered photo called {on}")
        centre = base(anchor.projection_center()[None])[0] + ground_h * up
    acc = np.zeros((3, 3))
    for im in rec.images.values():                             # the flight lines' direction on the ground
        a = base((im.cam_from_world().rotation.matrix().T @ np.array([1.0, 0.0, 0.0]))[None])[0]
        acc += np.outer(a, a) / max(a @ a, 1e-12)
    e1 = np.linalg.eigh(acc)[1][:, -1]
    # an eigenvector's sign is arbitrary: point e1 along the image x of the anchor photo (else the
    # first photo by name), so an offset means the same ground in another reconstruction
    if base((anchor.cam_from_world().rotation.matrix().T @ np.array([1.0, 0.0, 0.0]))[None])[0] @ e1 < 0:
        e1 = -e1
    e2 = np.cross(up, e1)
    if offset_m is not None:                                   # a grid of blocks: steps along the block's sides
        centre = centre + (offset_m[0] * e1 + offset_m[1] * e2) / unit_m
    half, rise = block_m / 2 / unit_m, rise_m / unit_m
    box = lambda hw: np.array([centre + a * hw * e1 + b * hw * e2 + h * rise * up
                               for a in (-1, 1) for b in (-1, 1) for h in (-1, 1)])
    corners, outer = box(half), box(half * (1 + margin))
    views = []
    for im in rec.images.values():
        cam = rec.cameras[im.camera_id]
        p = np.array(cam.params, dtype=float)
        T = im.cam_from_world().matrix()
        uvs = []
        for c in (corners, outer):
            X = c @ T[:, :3].T + T[:, 3]
            if (X[:, 2] <= 0).any():
                break
            uvs.append(X[:, :2] / X[:, 2:3] * [p[0], p[1]] + [p[2], p[3]])   # pinhole: the undistorted photo
        if len(uvs) < 2:
            continue
        (x0, y0), (x1, y1) = np.floor(uvs[0].min(0)).astype(int), np.ceil(uvs[0].max(0)).astype(int)
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, cam.width), min(y1, cam.height)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        share = (cx1 - cx0) * (cy1 - cy0) / ((x1 - x0) * (y1 - y0))
        if share < min_share:
            continue
        if margin:                                             # the crop reaches past the block; the test above does not
            (x0, y0), (x1, y1) = np.floor(uvs[1].min(0)).astype(int), np.ceil(uvs[1].max(0)).astype(int)
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, cam.width), min(y1, cam.height)
        views.append((im, p, share, (cx0, cy0, cx1, cy1)))
    geom = {"centre": centre.tolist(), "e1": e1.tolist(), "e2": e2.tolist(), "half_units": half}
    return geom, views


WATER_WIDTH, WATER_BOX, WATER_TEX, WATER_MIN = 1368, 31, 3.9, 0.01


def water_mask(rgb):
    """Water in a survey photo by texture: water is smooth and gravel is all edges. True where the
    mean |Laplacian| over WATER_BOX px, at WATER_WIDTH px across, is under WATER_TEX (80% of the
    1st percentile on a dry L2 photo, so dry ground never passes), opened and closed, kept as
    regions over WATER_MIN of the frame. Returns a mask the size of `rgb`. Whitewater (textured)
    is missed."""
    import cv2
    H, W = rgb.shape[:2]
    small = cv2.resize(rgb, (WATER_WIDTH, round(H * WATER_WIDTH / W)), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    e = cv2.boxFilter(np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.0), cv2.CV_32F)), -1,
                      (WATER_BOX, WATER_BOX))
    m = (e < WATER_TEX).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    big = np.zeros(n, bool)
    big[1:] = st[1:, cv2.CC_STAT_AREA] > WATER_MIN * m.size
    return cv2.resize(big[lab].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)


def block_crop(rec, full, scene, up, unit_m, block_m, on=None, rise_m=2.0, min_share=0.4, offset_m=None, margin=0.0,
               water=False):
    """A survey's photos cut down to one square block of ground, under the middle of the photos or,
    with `on`, under the photo of that name, moved by `offset_m` (metres along the block's two
    sides) for a grid of blocks; the block reaches `rise_m` above and below the ground
    (keep it well under the flight height, or no photo shows enough of it). Each photo is undistorted first
    and the crop gets a plain pinhole camera (undistorting a crop whose distortion centre lies
    outside it, as gsplat would per camera, goes wrong at the frame edges). The block's sides
    follow the flight lines, so a photo's crop is close to the block itself; photos showing less
    than `min_share` of the block are left out (lower it when the block is about one photo's
    footprint, as on a low flight, so photos that see part of it still count; 0.9 keeps only
    photos that hold nearly all of it). `margin` widens each crop past the block by that share of
    its size, so the block's edges train with their surroundings. With `water` each crop also gets
    a mask (scene/masks, white = train) leaving water out of the loss (water_mask). Sparse points are kept inside the block. Writes
    scene/images, images_2 and sparse/0; returns (photos kept, points kept, block geometry)."""
    import cv2
    import pycolmap
    geom, views = block_views(rec, up, unit_m, block_m, on, rise_m, min_share, offset_m, margin)
    centre, e1, e2, half = (np.array(geom["centre"]), np.array(geom["e1"]), np.array(geom["e2"]),
                            geom["half_units"])
    rise = rise_m / unit_m
    out = pycolmap.Reconstruction()
    for im, p, _, (cx0, cy0, cx1, cy1) in views:
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])      # OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
        # long side capped: on a 4 GB card large crops push the renders out of GPU memory
        s = min(1.0, MAX_CROP_SIDE / max(cx1 - cx0, cy1 - cy0))
        w, h = int(round((cx1 - cx0) * s)), int(round((cy1 - cy0) * s))
        src = cv2.imread(str(full / "images" / im.name))
        flat = cv2.undistort(src, K, p[4:8], None, K)
        band = Image.fromarray(cv2.cvtColor(flat[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB))
        if water:
            wet = water_mask(cv2.cvtColor(flat, cv2.COLOR_BGR2RGB))[cy0:cy1, cx0:cx1]
            (scene / "masks").mkdir(exist_ok=True)
            Image.fromarray(np.where(wet, 0, 255).astype(np.uint8)).resize((w, h), Image.NEAREST).save(
                scene / "masks" / (Path(im.name).stem + ".png"))
        if s < 1.0:
            band = band.resize((w, h), Image.LANCZOS)
        band.save(scene / "images" / im.name, quality=95)
        band.resize((w // 2, h // 2), Image.LANCZOS).save(scene / "images_2" / (Path(im.name).stem + ".png"))
        pin = [p[0] * s, p[1] * s, (p[2] - cx0) * s, (p[3] - cy0) * s]
        out.add_camera_with_trivial_rig(pycolmap.Camera(model="PINHOLE", width=w, height=h, params=pin,
                                                         camera_id=im.image_id))
        out.add_image_with_trivial_frame(pycolmap.Image(name=im.name, camera_id=im.image_id,
                                                        image_id=im.image_id), im.cam_from_world())
    for q in rec.points3D.values():
        d = q.xyz - centre
        if abs(d @ e1) < 1.1 * half and abs(d @ e2) < 1.1 * half and abs(d @ up) < 5 * rise:
            out.add_point3D(q.xyz, pycolmap.Track(), q.color)
    (scene / "sparse" / "0").mkdir(parents=True)
    out.write(str(scene / "sparse" / "0"))
    return out.num_reg_images(), len(out.points3D), geom


def stage_ground(job):
    import pycolmap
    from scipy.spatial import cKDTree
    full, scene = job.dir / "full", job.dir / "scene"
    rec = pycolmap.Reconstruction(str(full / "sparse" / "0"))
    # known_h: the camera height in COLMAP units when too little ground lies under the cameras
    # (a short stretch along a slope), e.g. measured on the longer walk it was cut from
    cams, up, H, path = ground_frame(rec, plane=job.d.get("up_from") == "plane", known_h=job.d.get("cam_h_units"))
    unit_m = job.d.get("cam_m", CAM_M) / H
    radius_m = job.d.get("radius_m", RADIUS_M)
    if job.d.get("block_m"):
        shutil.rmtree(scene, ignore_errors=True)
        (scene / "images").mkdir(parents=True)
        (scene / "images_2").mkdir()
        n, npts, geom = block_crop(rec, full, scene, up, unit_m, job.d["block_m"], job.d.get("block_on"),
                                   job.d.get("block_rise_m") or 2.0, job.d.get("block_min_share") or 0.4,
                                   job.d.get("block_offset_m"), job.d.get("block_margin") or 0.0,
                                   bool(job.d.get("water_mask")))
        if n < 10:
            raise RuntimeError(f"only {n} photos show the block")
        g = {"up": up.tolist(), "cam_height_units": H, "unit_m": unit_m, "keep_bottom": 1.0, "y0": 0,
             "points_before": len(rec.points3D), "points_after": npts, "path_m": path * unit_m,
             "block_m": job.d["block_m"], "factor": job.d.get("factor", 2), "block": geom}
        (scene / "ground.json").write_text(json.dumps(g, indent=1))
        return {"keep_bottom": 1.0, "photos_in_block": n, "points": npts}
    w = job.d["window"]
    if "keep" in w:                                   # imported scenes: set by hand
        keep = float(w["keep"])
    else:
        keep = float(np.clip(1 - (w["horizon"] + HORIZON_MARGIN), *KEEP_RANGE)) if w["horizon"] > 0 else KEEP_RANGE[1]
    shutil.rmtree(scene, ignore_errors=True)
    (scene / "images").mkdir(parents=True)
    (scene / "images_2").mkdir()
    cam = rec.cameras[next(iter(rec.cameras))]
    y0 = int(round(cam.height * (1 - keep)))
    for im in rec.images.values():
        with Image.open(full / "images" / im.name) as src:
            band = src.crop((0, y0, src.width, src.height))
            band.save(scene / "images" / im.name, quality=95)
            # gsplat's --data-factor 2 reads images_2; PNG avoids a second JPEG pass
            band.resize((band.width // 2, band.height // 2), Image.LANCZOS).save(
                scene / "images_2" / (Path(im.name).stem + ".png"))
    params = np.array(cam.params, dtype=float)
    params[cy_index(cam)] -= y0
    cam.params = params
    cam.height = cam.height - y0
    ids = np.array(list(rec.points3D.keys()))
    xyz = np.array([rec.points3D[i].xyz for i in ids])
    base = lambda x: x - np.outer(x @ up, up)
    hor, near = cKDTree(base(cams)).query(base(xyz))
    rel = (xyz - cams[near]) @ up
    lo, hi = job.d.get("band", (-2.0, 0.5))           # camera heights below / above the camera kept
    drop = ids[(hor > radius_m / unit_m) | (rel < lo * H) | (rel > hi * H)]
    before = len(ids)
    for pid in drop:
        rec.delete_point3D(int(pid))
    (scene / "sparse" / "0").mkdir(parents=True)
    rec.write(str(scene / "sparse" / "0"))
    g = {"up": up.tolist(), "cam_height_units": H, "unit_m": unit_m, "keep_bottom": keep, "y0": y0,
         "points_before": before, "points_after": len(rec.points3D), "path_m": path * unit_m,
         "factor": job.d.get("factor", 2)}
    (scene / "ground.json").write_text(json.dumps(g, indent=1))
    return {"keep_bottom": round(keep, 2), "path_m": round(path * unit_m, 1), "points": len(rec.points3D)}


# ---------------------------------------------------------------- scene frame (trained, normalised)

class Frame:
    """Up vector, scale, path and ground heights of a job's scene in gsplat's trained frame."""

    def __init__(self, scene):
        from datasets.colmap import Parser
        from scipy.spatial import cKDTree
        g = json.loads((Path(scene) / "ground.json").read_text())
        n = len(images_in(Path(scene) / "images"))
        p = Parser(data_dir=str(scene), factor=g.get("factor", 2), normalize=True, test_every=test_every(n))
        s = float(np.linalg.norm(p.transform[:3, 0]))
        up = p.transform[:3, :3] @ np.array(g["up"]) / s
        self.up = up / np.linalg.norm(up)
        self.m = g["unit_m"] / s                       # metres per trained unit
        self.cam_h = g["cam_height_units"] * s
        self.parser = p
        self.names = list(p.image_names)
        self.cams = p.camtoworlds[:, :3, 3]
        self.path = self.cams[np.argsort(self.names)]
        self.hp = p.points @ self.up
        self.tree = cKDTree(self.base(p.points))
        self.path_tree = cKDTree(self.base(self.cams))
        self.cam_tree = cKDTree(self.cams)
        self.block = None                              # drone blocks: centre, two ground axes, half size
        if "block" in g:
            b, T = g["block"], p.transform
            self.block = (T[:3, :3] @ np.array(b["centre"]) + T[:3, 3], T[:3, :3] @ np.array(b["e1"]) / s,
                          T[:3, :3] @ np.array(b["e2"]) / s, b["half_units"] * s)
        K = next(iter(p.Ks_dict.values()))
        self.focal = float(K[0, 0])
        self.width = next(iter(p.imsize_dict.values()))[0]

    def base(self, x):
        return x - np.outer(x @ self.up, self.up)

    def height_m(self, xyz):
        """Signed height above the local ground (median of the 8 nearest sparse points), metres."""
        _, idx = self.tree.query(self.base(xyz), k=8)
        return (xyz @ self.up - np.median(self.hp[idx], axis=1)) * self.m

    def path_dist_m(self, xyz):
        return self.path_tree.query(self.base(xyz))[0] * self.m

    def seen_by(self, xyz):
        """How many training cameras have each point inside the image and in front of them."""
        p = self.parser
        n = np.zeros(len(xyz), np.int32)
        for c2w, cid in zip(p.camtoworlds, p.camera_ids):
            K = p.Ks_dict[cid]
            w, h = p.imsize_dict[cid]
            w2c = np.linalg.inv(c2w)
            cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]
            z = cam[:, 2]
            front = z > 1e-6
            zs = np.where(front, z, 1.0)
            u = K[0, 0] * cam[:, 0] / zs + K[0, 2]
            v = K[1, 1] * cam[:, 1] / zs + K[1, 2]
            n += front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        return n

    def poses(self, orbit=False):
        """Camera-to-world matrices (OpenCV axes): eye height looking down the trail, and top-down.
        With `orbit` (photo sets circling a spot, no walking order), both centre on the ground the
        cameras look at instead: the median sparse point, at the local ground height."""
        u, k = self.up, len(self.path) // 2
        if orbit:
            pts = self.parser.points
            c = np.median(pts, axis=0)
            near = np.linalg.norm(self.base(pts) - self.base(c[None]), axis=1) < 0.5 / self.m
            h = np.percentile(pts[near] @ u, 20) if near.sum() > 20 else c @ u
            centre = c - (c @ u - h) * u
            d = centre - self.path[k]                  # from a camera towards the centre
            t = d - (d @ u) * u
            t /= np.linalg.norm(t)
            ground = centre - (AHEAD_M / self.m) * t   # the top view below then sits over the centre
        else:
            d = self.path[min(k + 8, len(self.path) - 1)] - self.path[max(k - 8, 0)]
            t = d - (d @ u) * u
            t /= np.linalg.norm(t)
            ground = self.path[k] - self.cam_h * u

        def c2w(f, dn, pos):
            M = np.eye(4)
            M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = np.cross(dn, f), dn, f, pos
            return M

        pitch = np.radians(25)
        f = np.cos(pitch) * t - np.sin(pitch) * u
        right = np.cross(f, u)
        right /= np.linalg.norm(right)
        return {"eye": c2w(f, np.cross(f, right), ground + EYE_M / self.m * u),
                "top": c2w(-u, -t, ground + AHEAD_M / self.m * t + TOP_M / self.m * u)}


def test_every(n):
    """Hold out frames 0 and n/2 (gsplat holds out every index divisible by this)."""
    return max(2, n // 2)


# ---------------------------------------------------------------- PLY

def read_ply(path):
    with open(path, "rb") as f:
        props, n = [], 0
        while True:
            line = f.readline()
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            elif line.startswith(b"property"):
                props.append(line.split()[-1].decode())
            elif line.startswith(b"end_header"):
                break
        data = np.frombuffer(f.read(n * 4 * len(props)), dtype="<f4").reshape(n, len(props)).copy()
    return props, data


def write_ply(path, props, data):
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(data)}"]
    head += [f"property float {p}" for p in props] + ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode())
        f.write(np.ascontiguousarray(data, dtype="<f4").tobytes())


def cols(props, *names):
    c = {p: i for i, p in enumerate(props)}
    return [c[n] for n in names]


XYZ = ("x", "y", "z")
SCALES = ("scale_0", "scale_1", "scale_2")
ROTS = ("rot_0", "rot_1", "rot_2", "rot_3")


def quat_mul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


# ---------------------------------------------------------------- train and finish

def stage_train(job):
    from datasets.colmap import Parser
    scene = job.dir / "scene"
    while subprocess.run(["pgrep", "-f", "simple_trainer"], capture_output=True).stdout.strip():
        time.sleep(60)                                 # one training at a time on the GPU
    n = len(images_in(scene / "images"))
    g = json.loads((scene / "ground.json").read_text())
    factor = g.get("factor", 2)
    p = Parser(data_dir=str(scene), factor=factor, normalize=True, test_every=test_every(n))
    len_max = LEN_M / (g["unit_m"] / float(np.linalg.norm(p.transform[:3, 0])))
    res = job.dir / "train"
    cmd = [sys.executable, "simple_trainer.py", "mcmc", "--data-dir", str(scene), "--result-dir", str(res),
           "--strategy.cap-max", str(job.d.get("cap", CAP)), "--opacity-reg", "0.001", "--data-factor", str(factor), "--sh-degree", "0",
           "--packed", "--random-bkgd", "--max-steps", str(STEPS), "--test-every", str(test_every(n)),
           "--eval-steps", str(STEPS), "--save-steps", str(STEPS), "--save-ply", "--ply-steps", str(STEPS),
           "--disable-video", "--disable-viewer", "--needle-lambda", str(NEEDLE_LAMBDA),
           "--needle-ratio", str(NEEDLE_RATIO), "--len-lambda", str(LEN_LAMBDA), "--len-max", f"{len_max:.7f}"]
    if job.d.get("antialiased"):                       # 2D filter with opacity compensation (Mip-Splatting style)
        cmd.append("--antialiased")
    if job.d.get("pose_opt"):                          # training cameras' poses refined along with the splats
        cmd.append("--pose-opt")
    with open(job.dir / "train.log", "w") as lf:
        r = subprocess.run(cmd, cwd=GSPLAT, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not (res / "ply" / f"point_cloud_{STEPS - 1}.ply").exists():
        raise RuntimeError(f"training failed (see {job.dir / 'train.log'})")
    val = json.loads((res / "stats" / f"val_step{STEPS - 1}.json").read_text())
    return {"psnr": round(val["psnr"], 2), "ssim": round(val["ssim"], 3), "lpips": round(val["lpips"], 3)}


def render_one(props, data, M, K, W, H, mode="classic"):
    """One view on black: camera-to-world M (OpenCV axes), 3x3 intrinsics K; `mode` antialiased for
    a splat trained that way."""
    import torch
    from gsplat.rendering import rasterization
    dev = "cuda"
    T = lambda names: torch.tensor(data[:, cols(props, *names)], device=dev, dtype=torch.float32)
    with torch.no_grad():
        img = rasterization(means=T(XYZ), quats=T(ROTS), scales=torch.exp(T(SCALES)),
                            opacities=torch.sigmoid(T(["opacity"])[:, 0]),
                            colors=T(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None, :],
                            viewmats=torch.tensor(np.linalg.inv(M), device=dev, dtype=torch.float32)[None],
                            Ks=torch.tensor(K, device=dev, dtype=torch.float32)[None], width=W, height=H,
                            sh_degree=0, backgrounds=torch.zeros(1, 3, device=dev), packed=True,
                            rasterize_mode=mode)[0]
    return (img[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def held_out_crop(fr, props, data, out, mode="classic"):
    """Bottom third of the held-out middle frame: the real frame above, the render below."""
    from datasets.colmap import Dataset
    p = fr.parser
    i = min(test_every(len(fr.names)), len(fr.names) - 1)
    ds = Dataset(p, split="val")
    real = ds[list(ds.indices).index(i)]["image"].numpy().astype(np.uint8)   # undistorted, as trained
    W, H = p.imsize_dict[p.camera_ids[i]]
    ren = render_one(props, data, p.camtoworlds[i], p.Ks_dict[p.camera_ids[i]], W, H, mode)
    H = min(H, real.shape[0], ren.shape[0])
    y0 = H * 2 // 3
    Image.fromarray(np.concatenate([real[y0:H, :W], ren[y0:H, :W]], 0)).save(out, quality=90)


def export_wang(fr, props, data, out):
    """Metres, +z up, ground at z = 0, the path along +x, centred on the path."""
    u = fr.up
    d = fr.path[-1] - fr.path[0]
    x = d - (d @ u) * u
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(u, x), u])               # rows: new axes in the trained frame
    centre = np.median(fr.path, axis=0) - fr.cam_h * u
    data = data.copy()
    xyz = cols(props, *XYZ)
    data[:, xyz] = (data[:, xyz] - centre) @ R.T * fr.m
    data[:, xyz[2]] -= np.median(data[:, xyz[2]])        # most splats are ground
    from scipy.spatial.transform import Rotation
    qx, qy, qz, qw = Rotation.from_matrix(R).as_quat()
    q = cols(props, *ROTS)
    qn = data[:, q] / np.linalg.norm(data[:, q], axis=1, keepdims=True)
    data[:, q] = quat_mul(np.broadcast_to(np.array([qw, qx, qy, qz]), qn.shape), qn)
    data[:, cols(props, *SCALES)] += np.log(fr.m)
    write_ply(out, props, data)
    ext = np.percentile(data[:, xyz], [1, 99], axis=0)
    return [round(float(v), 1) for v in ext[1] - ext[0]]


def stage_finish(job):
    scene = job.dir / "scene"
    fr = Frame(scene)
    props, data = read_ply(job.dir / "train" / "ply" / f"point_cloud_{STEPS - 1}.ply")
    xyz = data[:, cols(props, *XYZ)]
    scale = np.exp(data[:, cols(props, *SCALES)])
    h = fr.height_m(xyz)
    seen = fr.seen_by(xyz)
    big = scale.max(1) * fr.m > MAX_SPLAT_M
    band = (h < BAND_M[0]) | (h > BAND_M[1])
    if fr.block is None:
        far = fr.path_dist_m(xyz) > job.d.get("radius_m", RADIUS_M)
    else:                                             # a drone block: outside its square
        c, e1, e2, half = fr.block
        far = (np.abs((xyz - c) @ e1) > 1.02 * half) | (np.abs((xyz - c) @ e2) > 1.02 * half)
    rare = seen < MIN_CAMS
    keep = ~(big | band | far | rare)
    data, xyz, scale, h, seen = data[keep], xyz[keep], scale[keep], h[keep], seen[keep]
    ss = -np.sort(-scale, axis=1)
    needle = ss[:, 0] / np.maximum(ss[:, 1], 1e-20)
    px_thin = fr.focal * ss[:, 1] / np.maximum(fr.cam_tree.query(xyz)[0], 1e-9)
    near = np.abs(h) < 0.3
    rep = {"splats": int(len(data)), "removed_pct": round(100 * float((~keep).mean()), 1),
           "giants": int(big.sum()), "needle_over_6_pct": round(100 * float((needle > 6).mean()), 1),
           "thinner_than_pixel_pct": round(100 * float((px_thin < 1).mean()), 1),
           "within_0.3m_pct": round(100 * float(near.mean()), 1),
           "long_axis_p50_cm": round(100 * float(np.median(ss[:, 0])) * fr.m, 2),
           "near_ground_seen_by_p50": float(np.median(seen[near])) if near.any() else 0.0}
    f = fr.focal * VIEW_W / fr.width                  # the training camera's horizontal field of view
    K = np.array([[f, 0, VIEW_W / 2], [0, f, VIEW_H / 2], [0, 0, 1]])
    mode = "antialiased" if job.d.get("antialiased") else "classic"
    for name, M in fr.poses(orbit="start" not in job.d["window"]).items():
        Image.fromarray(render_one(props, data, M, K, VIEW_W, VIEW_H, mode)).save(job.dir / f"view_{name}.jpg", quality=90)
    held_out_crop(fr, props, data, job.dir / "held_out.jpg", mode)
    out = job.dir / f"{job.name}_wang.ply"
    rep["extent_m"] = export_wang(fr, props, data, out)
    rep["ply"] = str(out)
    (job.dir / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


# ---------------------------------------------------------------- index page

def index_page(gdir):
    rows = []
    for jf in sorted(gdir.glob("*/job.json")):
        j = Job(jf.parent)
        d, w = j.d, j.d.get("window", {})
        state = f"failed at {d['error']}" if d.get("error") else (d.get("done") or ["?"])[-1]
        win = (f"{cm.clock(w['start'])}–{cm.clock(w['end'])} · ground {w['ground']:.0%} · "
               f"turning {w.get('turning', 0):.1f} widths") if "start" in w else f"imported from {d.get('source', '?')}"
        stats, imgs, cmd = "", "", ""
        if j.done("finish"):
            stats = (f"{d['splats']:,} splats · {d['removed_pct']}% culled · needles {d['needle_over_6_pct']}% · "
                     f"thinner than a pixel {d['thinner_than_pixel_pct']}% · within 0.3 m of ground "
                     f"{d['within_0.3m_pct']}% · near ground seen by {d['near_ground_seen_by_p50']:.0f} frames · "
                     f"PSNR {d.get('psnr', '–')} · extent {d['extent_m']} m · path {d.get('path_m', '–')} m")
            imgs = "".join(f'<figure><img src="{j.name}/{f}" loading="lazy" alt=""><figcaption>{c}</figcaption></figure>'
                           for f, c in (("view_eye.jpg", "1.5 m, along the trail"),
                                        ("view_top.jpg", "straight down from 3 m"),
                                        ("held_out.jpg", "held-out frame: real above, render below")))
            win_ply = d["ply"].replace("/mnt/d/", "D:/")
            cmd = (f'<code>python scripts/build.py "{win_ply}" --preset ground -o web/data/{j.name} --look</code>')
        rows.append(f"<section><h2>{j.name}</h2><p class=m>{state} · {win}</p><p>{stats}</p>"
                    f"<div class=g>{imgs}</div><p>{cmd}</p></section>")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Ground Splats</title><style>{cm.STYLE}
.m{{color:var(--muted)}}.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:6px}}
.g img{{width:100%;border-radius:4px}}figure{{margin:0}}figcaption{{font-size:12px;color:var(--muted)}}
code{{font-size:12px;word-break:break-all}}</style></head><body><main><h1>Ground splats</h1>
<p class=m>One section per job (video window). Finished jobs have a tile-ready PLY: metres (camera assumed 1.6 m up),
+z up, ground at z = 0. Updated {time.strftime('%Y-%m-%d %H:%M')}.</p>{''.join(rows)}</main></body></html>"""
    (gdir / "index.html").write_text(page, encoding="utf-8")


# ---------------------------------------------------------------- workers

def run(args):
    out = Path(os.path.expanduser(args.out))
    gdir = out / "ground"
    gdir.mkdir(parents=True, exist_ok=True)
    # a job folder name resumes that job; a video folder name picks its windows (existing jobs resume)
    jobs = [j for v in args.videos
            for j in ([Job(gdir / v)] if (gdir / v / "job.json").exists() else pick(out, v, args.windows))]
    ready = threading.Condition()
    prep_done = threading.Event()

    def prep():
        for j in jobs:
            j.run("frames", stage_frames)
            j.run("colmap", stage_colmap)
            j.run("ground", stage_ground)
            index_page(gdir)
            with ready:
                ready.notify_all()
        prep_done.set()
        with ready:
            ready.notify_all()

    def gpu():
        pending = list(jobs)
        while pending:
            j = next((j for j in pending if j.failed or j.done("ground")), None)
            if j is None:
                if prep_done.is_set():
                    break
                with ready:
                    ready.wait(60)
                continue
            pending.remove(j)
            j.run("train", stage_train)
            j.run("finish", stage_finish)
            index_page(gdir)

    log(f"{len(jobs)} jobs: {', '.join(j.name for j in jobs)}")
    tp, tg = threading.Thread(target=prep), threading.Thread(target=gpu)
    tp.start()
    tg.start()
    tp.join()
    tg.join()
    index_page(gdir)
    log(f"all done -> {gdir / 'index.html'}")


def status(args):
    gdir = Path(os.path.expanduser(args.out)) / "ground"
    for jf in sorted(gdir.glob("*/job.json")):
        d = json.loads(jf.read_text())
        state = f"FAILED {d['error']}" if d.get("error") else (d.get("done") or ["?"])[-1]
        times = " ".join(f"{s} {d[s + '_s'] / 60:.0f}m" for s in STAGES if s + "_s" in d)
        print(f"{jf.parent.name:50s} {state:30s} {times}")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "_colmap":
        full = Path(sys.argv[2])
        reg, how, err = colmap(full, max(1, (os.cpu_count() or 2) - 2), sys.argv[3] if len(sys.argv) > 3 else "sequential",
                               json.loads(sys.argv[4]) if len(sys.argv) > 4 else None)
        print(json.dumps({"registered": reg, "mapper": how, "reproj_px": err}))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("videos", nargs="*")
    r.add_argument("--windows", type=int, default=1)
    s = sub.add_parser("status")
    i = sub.add_parser("import")
    i.add_argument("name")
    i.add_argument("src", help="COLMAP scene folder with an image folder and sparse/0")
    i.add_argument("--images", default="images", help="image folder inside SRC (images_2, images_4, ...)")
    i.add_argument("--keep", type=float, default=1.0, help="share of each frame kept, from the bottom")
    i.add_argument("--factor", type=int, default=2, help="training resolution divisor (1 = full)")
    ph = sub.add_parser("photos")
    ph.add_argument("name")
    ph.add_argument("folder", help="photos with GPS in EXIF, camera looking down")
    ph.add_argument("--cam-m", type=float, default=None, help="flight height (default: from the photos)")
    ph.add_argument("--radius-m", type=float, default=4.0, help="kept around the photo positions")
    ph.add_argument("--block-m", type=float, default=None, help="cut the photos to one block this wide")
    ph.add_argument("--block-on", default=None, help="centre the block under this photo (default: the middle)")
    ph.add_argument("--block-rise-m", type=float, default=None,
                    help="height the block reaches above and below the ground (default 2; less for low flights)")
    ph.add_argument("--block-min-share", type=float, default=None,
                    help="share of the block a photo must show to be kept (default 0.4; less for low flights)")
    ph.add_argument("--block-offset-m", default=None, type=lambda v: [float(x) for x in v.split(",")],
                    help="DX,DY: move the block this far along its sides (a grid of blocks)")
    ph.add_argument("--block-margin", type=float, default=None,
                    help="crop each photo this share wider than the block (default 0)")
    ph.add_argument("--water-mask", action="store_true",
                    help="with --block-m, leave water out of training (by texture; see water_mask)")
    ph.add_argument("--sequential", action="store_true",
                    help="the folder is a video's frames in time order, no GPS: sequential matching, camera height --cam-m (1.6)")
    ph.add_argument("--keep", type=float, default=1.0,
                    help="with --sequential, the share of each frame kept from the bottom (default 1)")
    ph.add_argument("--no-pose-opt", action="store_true",
                    help="keep the COLMAP poses fixed in training (photo jobs refine them by default)")
    ph.add_argument("--factor", type=int, default=2, help="training resolution divisor (1 = full)")
    for p in (r, s, i, ph):
        p.add_argument("--out", default=cm.DEFAULT_OUT)
    args = ap.parse_args()
    if args.cmd == "import":
        job = import_scene(Path(os.path.expanduser(args.out)), args.name, args.src, args.images, args.keep)
        job.save(factor=args.factor)
        return
    if args.cmd == "photos":
        job = photo_job(Path(os.path.expanduser(args.out)), args.name, args.folder, args.cam_m, args.radius_m,
                  args.block_m, args.factor, args.block_on, args.block_rise_m, args.block_min_share,
                  args.block_offset_m, args.block_margin, not args.no_pose_opt, args.sequential, args.keep)
        if args.water_mask:
            job.save(water_mask=True)
        return
    {"run": run, "status": status}[args.cmd](args)


if __name__ == "__main__":
    main()
