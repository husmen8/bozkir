"""Add the anti-needle flag (both trainers) and dense depth + no-video flags (2DGS); all off by default."""
import argparse
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("examples", help="gsplat's examples folder")
    ex = Path(ap.parse_args().examples)


    def patch(name, pairs):
        p = ex / name
        s = p.read_text()
        if "anti_needle_loss" in s:
            print(f"{name}: already patched")
            return
        for a, b in pairs:
            assert s.count(a) == 1, f"{name}: anchor not unique/missing: {a[:70]!r}"
            s = s.replace(a, b, 1)
        p.write_text(s)
        print(f"{name}: patched")


    NEEDLE_CFG = '''
        # Anti-needle regularizer (0 = off): needle_lambda * mean(relu(s1/s2 - needle_ratio))
        # + len_lambda * mean(relu(s1 - len_max)), s1 >= s2 the two largest scales,
        # len_max in scene units. Flat discs are not penalised.
        needle_lambda: float = 0.0
        needle_ratio: float = 6.0
        len_lambda: float = 0.0
        len_max: float = 0.0
    '''

    patch("simple_trainer.py", [
        ("from utils import AppearanceOptModule, CameraOptModule, knn, rgb_to_sh, set_random_seed\n",
         "from utils import AppearanceOptModule, CameraOptModule, knn, rgb_to_sh, set_random_seed\n"
         "from ground_reg import anti_needle_loss\n"),
        ("    # Scale regularization\n    scale_reg: float = 0.0\n",
         "    # Scale regularization\n    scale_reg: float = 0.0\n" + NEEDLE_CFG),
        ('''                loss += cfg.scale_reg * scale_reg_loss(self.splats["scales"])

                loss.backward()
    ''', '''                loss += cfg.scale_reg * scale_reg_loss(self.splats["scales"])
                if cfg.needle_lambda > 0.0 or cfg.len_lambda > 0.0:
                    needle, length = anti_needle_loss(
                        self.splats["scales"], cfg.needle_ratio, cfg.len_max
                    )
                    loss += cfg.needle_lambda * needle + cfg.len_lambda * length
                    if step % cfg.tb_every == 0:
                        self.writer.add_scalar("train/needle", needle.item(), step)
                        self.writer.add_scalar("train/length", length.item(), step)

                loss.backward()
    '''),
    ])

    patch("simple_trainer_2dgs.py", [
        ("from gsplat.losses import depth_l1_loss, l1_loss, ssim_loss\n",
         "from gsplat.losses import depth_l1_loss, l1_loss, ssim_loss\n"
         "from ground_reg import DenseDepth, anti_needle_loss\n"),
        ("    # Enable depth loss. (experimental)\n    depth_loss: bool = False\n",
         NEEDLE_CFG.lstrip("\n") + '''
        # Folder of dense per-image depth maps (<image stem>.npy, float16, training
        # resolution, 0 = none), used as an L1 loss in disparity space ("" = off)
        dense_depth: str = ""
        # Weight for the dense depth loss
        dense_depth_lambda: float = 1e-2
        # Skip the trajectory video after evaluation
        disable_video: bool = False

        # Enable depth loss. (experimental)
        depth_loss: bool = False
    '''),
        ('''        self.valset = Dataset(self.parser, split="val")
            self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
    ''', '''        self.valset = Dataset(self.parser, split="val")
            self.dense_depth = (
                DenseDepth(cfg.dense_depth, self.trainset, self.device)
                if cfg.dense_depth
                else None
            )
            self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
    '''),
        ('''                render_mode="RGB+ED" if cfg.depth_loss else "RGB+D",''',
         '''                render_mode="RGB+ED"
                    if cfg.depth_loss or self.dense_depth
                    else "RGB+D",'''),
        ('''            if cfg.normal_loss:
                    if step > cfg.normal_start_iter:''', '''            if self.dense_depth is not None:
                    dense_loss = self.dense_depth.loss(
                        image_ids, depths, alphas, self.scene_scale
                    )
                    if dense_loss is not None:
                        loss += dense_loss * cfg.dense_depth_lambda
                        if step % cfg.tb_every == 0:
                            self.writer.add_scalar("train/dense_depth", dense_loss.item(), step)
                if cfg.needle_lambda > 0.0 or cfg.len_lambda > 0.0:
                    needle, length = anti_needle_loss(
                        self.splats["scales"], cfg.needle_ratio, cfg.len_max, two_d=True
                    )
                    loss += cfg.needle_lambda * needle + cfg.len_lambda * length
                    if step % cfg.tb_every == 0:
                        self.writer.add_scalar("train/needle", needle.item(), step)
                        self.writer.add_scalar("train/length", length.item(), step)

                if cfg.normal_loss:
                    if step > cfg.normal_start_iter:'''),
        ('''                self.eval(step)
                    self.render_traj(step)
    ''', '''                self.eval(step)
                    if not cfg.disable_video:
                        self.render_traj(step)
    '''),
    ])


if __name__ == "__main__":
    main()
