"""Ground-capture regularizers shared by simple_trainer.py and simple_trainer_2dgs.py.

anti_needle_loss: penalises needles (long / middle axis above `ratio`) and long
streaks (long axis above `max_len`, scene units); flat discs are left alone.

DenseDepth: per-image depth maps (<image stem>.npy, float16, training
resolution, 0 = no depth) used as an L1 loss in disparity space.

torch is imported on use, so the file also loads where gsplat is not installed.
"""
import math
from pathlib import Path

import numpy as np


def anti_needle_loss(log_scales, ratio=6.0, max_len=0.0, two_d=False):
    import torch
    import torch.nn.functional as F
    s = torch.exp(log_scales)
    if two_d:
        s = s[:, :2]  # 2DGS surfels: the third scale is unused
    s = torch.sort(s, dim=1, descending=True).values
    needle = F.relu(s[:, 0] / s[:, 1].clamp_min(1e-12) - ratio).mean()
    length = F.relu(s[:, 0] - max_len).mean() if max_len > 0 else s.new_zeros(())
    return needle, length


class DenseDepth:
    def __init__(self, folder, trainset, device):
        import torch
        folder = Path(folder)
        parser = trainset.parser
        self.maps, missing = {}, 0
        for item, index in enumerate(trainset.indices):
            f = folder / (Path(parser.image_names[index]).stem + ".npy")
            if f.exists():
                self.maps[item] = torch.from_numpy(np.load(f))
            else:
                missing += 1
        self.device = device
        print(f"Dense depth: {len(self.maps)} maps, {missing} frames without one (fit failed)")

    def loss(self, image_ids, depths, alphas, scene_scale):
        """L1 in disparity space over covered pixels (alpha > 0.5) with depth; None when the
        frame has no map. Rendered depth is clamped to 0.2x the target so empty pixels cannot explode."""
        import torch
        gt = self.maps.get(int(image_ids[0]))
        if gt is None:
            return None
        gt = gt.to(self.device, non_blocking=True).float()[None, :, :, None]
        valid = (gt > 0) & (alphas.detach() > 0.5)
        if valid.sum() < 100:
            return None
        g = gt[valid]
        pred = torch.maximum(depths[valid], 0.2 * g)
        loss = (1.0 / pred - 1.0 / g).abs().mean() * scene_scale
        if not math.isfinite(loss.item()):
            raise RuntimeError("dense depth loss is NaN/inf; stopping")
        return loss
