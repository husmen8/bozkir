"""Dense depth flag for simple_trainer.py (3DGS), same as the 2DGS one; off by default."""
import argparse
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("examples", help="gsplat's examples folder")
    ex = Path(ap.parse_args().examples)
    p = ex / "simple_trainer.py"
    s = p.read_text()
    if "DenseDepth" in s:
        sys.exit("simple_trainer.py: already patched")
    pairs = [
        ("from ground_reg import anti_needle_loss\n", "from ground_reg import DenseDepth, anti_needle_loss\n"),
        ("    needle_lambda: float = 0.0\n    needle_ratio: float = 6.0\n    len_lambda: float = 0.0\n    len_max: float = 0.0\n",
         "    needle_lambda: float = 0.0\n    needle_ratio: float = 6.0\n    len_lambda: float = 0.0\n    len_max: float = 0.0\n"
         "    # Folder of dense per-image depth maps (<image stem>.npy, float16, training\n"
         "    # resolution, 0 = none), used as an L1 loss in disparity space (\"\" = off)\n"
         "    dense_depth: str = \"\"\n"
         "    # Weight for the dense depth loss\n"
         "    dense_depth_lambda: float = 1e-2\n"),
        ('''            self.valset = Dataset(self.parser, split="val")
            self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
    ''', '''            self.valset = Dataset(self.parser, split="val")
            self.dense_depth = (
                DenseDepth(cfg.dense_depth, self.trainset, self.device)
                if cfg.dense_depth
                else None
            )
            self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
    '''),
        ('''                render_mode="RGB+ED" if cfg.depth_loss else "RGB",
                    masks=masks,''', '''                render_mode="RGB+ED"
                    if cfg.depth_loss or self.dense_depth
                    else "RGB",
                    masks=masks,'''),
        ('''            if cfg.needle_lambda > 0.0 or cfg.len_lambda > 0.0:
                    needle, length = anti_needle_loss(
                        self.splats["scales"], cfg.needle_ratio, cfg.len_max
                    )''', '''            dense_loss = None
                if self.dense_depth is not None:
                    dense_loss = self.dense_depth.loss(
                        image_ids, depths, alphas, self.scene_scale
                    )
                    if dense_loss is not None:
                        loss += dense_loss * cfg.dense_depth_lambda
                        if step % cfg.tb_every == 0:
                            self.writer.add_scalar("train/dense_depth", dense_loss.item(), step)
                if cfg.needle_lambda > 0.0 or cfg.len_lambda > 0.0:
                    needle, length = anti_needle_loss(
                        self.splats["scales"], cfg.needle_ratio, cfg.len_max
                    )'''),
        ('''            desc = f"loss={loss.item():.3f}| sh degree={sh_degree_to_use}| "
    ''', '''            desc = f"loss={loss.item():.3f}| sh degree={sh_degree_to_use}| "
                if dense_loss is not None:
                    desc += f"dense depth={dense_loss.item():.4f}| "
    '''),
    ]
    for a, b in pairs:
        assert s.count(a) == 1, f"anchor not unique/missing: {a[:70]!r}"
        s = s.replace(a, b, 1)
    p.write_text(s)
    print("simple_trainer.py: dense depth patched")


if __name__ == "__main__":
    main()
