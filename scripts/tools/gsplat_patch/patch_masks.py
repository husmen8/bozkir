"""Per-image masks for gsplat's COLMAP dataset: <data dir>/masks/<image stem>.png (white = train,
black = leave out of the loss), resized to the training image; none without that folder."""
import argparse
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("examples", help="gsplat's examples folder")
    p = Path(ap.parse_args().examples) / "datasets" / "colmap.py"
    s = p.read_text()
    if "image_mask(" in s:
        sys.exit("datasets/colmap.py: already patched")
    old = "        mask = self.parser.mask_dict[camera_id]\n"
    if s.count(old) != 1:
        sys.exit("datasets/colmap.py: anchor not found")
    s = s.replace(old, old + (
        "        extra = image_mask(self.parser, index, image.shape[1], image.shape[0])\n"
        "        if extra is not None:\n"
        "            mask = extra if mask is None else (mask & extra)\n"))
    helper = '''

def image_mask(parser, index, width, height):
    """The image's own mask from <data dir>/masks/<stem>.png, as bool (True = train), or None."""
    path = os.path.join(parser.data_dir, "masks",
                        os.path.splitext(os.path.basename(parser.image_names[index]))[0] + ".png")
    if not os.path.exists(path):
        return None
    m = imageio.imread(path)
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != (height, width):
        m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
    return m > 127
'''
    s = s.rstrip("\n") + "\n" + helper
    p.write_text(s)
    print("datasets/colmap.py: patched")


if __name__ == "__main__":
    main()
