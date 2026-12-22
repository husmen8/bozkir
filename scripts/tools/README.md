# Capture tools

Helpers for finding and preparing ground captures. They sit outside the
method: nothing in `bozkir/`, the export or the viewer depends on them, and
their output is an ordinary PLY that `scripts/build.py` takes like any other
capture. They run in WSL with a CUDA build of gsplat (`~/gs` environment).

| Tool | Input | Output |
|---|---|---|
| `clipminer.py` | long walking or drone videos (links or files) | scored windows, a review page, COLMAP-posed frame sets |
| `groundsplat.py` | a skimmed video, a COLMAP scene, or a folder of drone photos | a ground-only splat in metres, +z up, ready for `build.py --preset ground` |
| `gsplat_patch/` | a gsplat checkout | the training flags `groundsplat.py` uses |
| `dronefind.py` | research data repositories | drone photo sets judged by their own EXIF/XMP, a gallery page |

## clipminer

    python clipminer.py serve                 # queue page: paste links, review windows
    python clipminer.py run QUEUE.txt         # the same without the page
    python clipminer.py rewindow [NAME ...]   # re-score cached passes

A 1 fps pass (SegFormer class shares, horizon, optical flow, brightness, and
the sideways motion of tracked corners) scores every window inside a shot:
ground share up, sky and people down, steady walking pace, and a bonus for
turning, since switchbacks and look-arounds see the same ground from several
directions.

## groundsplat

    python groundsplat.py run VIDEO|JOB [...] [--windows N]
    python groundsplat.py import NAME COLMAP_DIR [--images images_2]
    python groundsplat.py photos NAME PHOTO_DIR [--block-m 30 [--block-on PHOTO]] [--factor 1]
                              [--block-rise-m 0.4 --block-min-share 0.15]   # low flights
                              [--block-offset-m DX,DY --block-margin 0.1]   # grid of blocks
                              [--no-pose-opt]   # photo jobs refine camera poses in training by default
    python groundsplat.py status

Stages, each resumable: frames (sharpest per 1/5 s at full rate), COLMAP
(sequential matching with loop detection for video, spatial matching by GPS
for photos), ground crop (the band below the horizon, or for a survey every
photo cut to one square block), 3DGS MCMC training with an anti-needle loss,
then a cull and the export. A job folder holds a report, eye-height and
top-down renders, a held-out frame against its render, and the PLY; an
index page lists every job.

Scale comes from the camera height: 1.6 m for walking footage, the flight
height in the photos' XMP for a drone survey.

## dronefind

    python dronefind.py search      # Zenodo, Dryad, Figshare, PANGAEA, Mendeley, OSF, OpenTopography, ODM samples
    python dronefind.py peek        # range reads only: EXIF/XMP and previews of up to 40 photos a set
    python dronefind.py page        # index.html: passes, near misses with the failed rule, unreadable sets
    python dronefind.py url URL     # one zip or photo folder, printed

Search pairs drone terms (UAV, drone, SfM, photogrammetry, DJI) with
riverside terms (gravel bar, grain size, bank erosion, floodplain, ...).
Peek reads zip central directories (stored inner zips too) and the first
64 KB of sampled photos: camera model, focal length, image size, exposure,
DJI RelativeAltitude and GimbalPitchDegree, and the embedded preview; six
previews of the best flight get SegFormer ground/water/vegetation shares.
A set passes at a median height of 5-25 m, at most 10 mm/px, at least 60
photos in one flight, and either 20% of photos pitched -30 to -75 degrees
or a height of at most 15 m.

## gsplat_patch

    ~/gs/bin/python gsplat_patch/apply.py ~/gsplat

Adds, all off by default: an anti-needle loss (long/middle axis ratio and
long-axis length) to both trainers, a dense depth loss, a no-video flag for
the 2DGS trainer, and a contiguity fix in the packed 2DGS backward pass.
