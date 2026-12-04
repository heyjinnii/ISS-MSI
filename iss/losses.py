import math

import torch
import torch.nn.functional as F


def angular_error(pred, gt, safe_v=0.999999):
    """Per-sample angular error in degrees between spectra [B, C] (Eq. 13)."""
    pred = F.normalize(pred, dim=1)
    gt = F.normalize(gt, dim=1)
    dot = torch.clamp(torch.sum(pred * gt, dim=1), -safe_v, safe_v)
    return torch.acos(dot) * (180 / math.pi)


def reconstruction_loss(recon, image):
    """L1 + MSE between the reconstructed image I_hat and the input I (per-sample mean).

    Note: the paper (Eq. 12) writes only the L1 term; all released models were trained
    with L1 + MSE.
    """
    l1 = (recon - image).abs().mean(dim=[1, 2, 3])
    l2 = ((recon - image) ** 2).mean(dim=[1, 2, 3])
    return l1 + l2


def compute_loss(out, image, gt_illum, weights):
    """Total loss = w_ae * AE + w_recon * (L1 + MSE).

    Main models: w_ae = 1.0, w_recon = 0.5. Fig. 6 model: w_ae = 0.2, w_recon = 1.0.
    Returns (total_loss, per-sample AE in degrees, per-sample recon loss).
    """
    recon = out['recon']
    recon = recon / recon.max(dim=1, keepdim=True)[0]
    rec = reconstruction_loss(recon, image)

    est = out['illum']
    est = est / est.max(dim=1, keepdim=True)[0]
    ae = angular_error(est, gt_illum)

    total = weights['ae'] * ae.mean() + weights['recon'] * rec.mean()
    return total, ae, rec
