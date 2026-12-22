"""Apply the ground-capture changes to a gsplat checkout (all flags default off).

    ~/gs/bin/python apply.py ~/gsplat

1. ground_reg.py into examples/ (anti-needle loss, dense depth loss)
2. simple_trainer.py: --needle-lambda/--needle-ratio/--len-lambda/--len-max;
   simple_trainer_2dgs.py: the same plus --dense-depth and --disable-video
3. simple_trainer.py: --dense-depth
4. gsplat/cuda/_wrapper.py: packed 2DGS backward takes a strided depth
   gradient when depth is a render channel (RGB+ED); made contiguous
5. datasets/colmap.py: per-image masks from <data dir>/masks/<stem>.png
Each step is skipped when already applied.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gsplat", help="the gsplat checkout")
    root = Path(ap.parse_args().gsplat).expanduser()
    here = Path(__file__).resolve().parent
    ex = root / "examples"
    shutil.copy(here / "ground_reg.py", ex / "ground_reg.py")
    for script in ("patch_needle.py", "patch_depth_3dgs.py", "patch_masks.py"):
        subprocess.run([sys.executable, str(here / script), str(ex)])
    w = root / "gsplat" / "cuda" / "_wrapper.py"
    s = w.read_text()
    fix = "        v_depths = v_depths.contiguous()\n"
    if fix in s:
        print("_wrapper.py: already patched")
        return
    i = s.index("class RegisterProjection2DGSPacked")
    j = s.index(") = ctx.saved_tensors\n", i) + len(") = ctx.saved_tensors\n")
    s = s[:j] + "        # depth used as a render channel (RGB+ED) arrives as a strided slice\n" + fix + s[j:]
    w.write_text(s)
    print("_wrapper.py: patched")


if __name__ == "__main__":
    main()
