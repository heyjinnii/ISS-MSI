"""Reflectance-oriented variant of ISS used ONLY for the reflectance visualisation (Fig. 6).

Differences from the main ISS model (see README, "Fig. 6 model"):
  * the reflectance decoder is a U-Net style decoder that also receives the two
    intermediate SFE features through skip connections (the main model decodes F_N only);
  * the SFE uses 3x3 stride-2 convolutions and the abundance embedding a 5x5 stride-4 conv;
  * it was trained with a reconstruction-weighted loss, (L1 + MSE) + 0.2 * AE.
Its illumination accuracy is lower than the main model (KAUST 6.78 / CAVE 9.82 mean AE).
"""
import torch
import torch.nn as nn

from .gmm import BatchImageGMM
from .iss import FeatureMixingBlock


class SkipEncoder(nn.Module):
    """SFE split into blocks so that intermediate features can be passed to the decoder."""

    def __init__(self, in_channels):
        super().__init__()
        self.block1 = nn.Sequential(nn.Conv2d(in_channels, 32, kernel_size=1, stride=1), nn.LeakyReLU(0.1))
        self.block2 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.LeakyReLU(0.1))
        self.block3 = nn.Sequential(nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.LeakyReLU(0.1))

    def forward(self, x):
        skip1 = self.block1(x)        # [B, 32, H, W]
        skip2 = self.block2(skip1)    # [B, 64, H/2, W/2]
        skip3 = self.block3(skip2)    # [B, 128, H/4, W/4]
        return skip1, skip2, skip3


class SkipDecoder(nn.Module):
    """Upsamples F_N (H/4) back to full resolution, concatenating the SFE skip features."""

    def __init__(self, out_channels):
        super().__init__()
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.conv1 = nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=3, stride=1, padding=1), nn.LeakyReLU(0.1),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1), nn.LeakyReLU(0.1))
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(32 + 32, 32, kernel_size=3, stride=1, padding=1), nn.LeakyReLU(0.1),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1), nn.LeakyReLU(0.1))
        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1, stride=1)

    def forward(self, skip1, skip2, feature):
        x = self.conv1(torch.cat([self.up1(feature), skip2], dim=1))
        x = self.conv2(torch.cat([self.up2(x), skip1], dim=1))
        return self.out_conv(x)


class ISSRecon(nn.Module):
    def __init__(self, in_channels=31, n_endmembers=5, num_iters=6, illum_bands=None, gmm_slots=50):
        super().__init__()
        illum_bands = illum_bands or in_channels
        assert illum_bands == in_channels, 'ISSRecon was only used with in_channels == illum_bands'
        self.in_channels = in_channels
        self.illum_bands = illum_bands
        self.n_endmembers = n_endmembers

        self.sfe = SkipEncoder(in_channels)
        self.gmm = BatchImageGMM(n_endmembers, in_channels, gmm_slots)
        self.fmb = FeatureMixingBlock(in_channels, hidden_dim=128, iters=num_iters)
        self.abundance_embed = nn.Sequential(
            nn.Conv2d(n_endmembers, n_endmembers, kernel_size=5, stride=4, padding=1), nn.LeakyReLU(0.1))
        self.endmember_embed = nn.Sequential(nn.Linear(in_channels, in_channels), nn.LeakyReLU(0.1))
        self.reflectance_decoder = SkipDecoder(in_channels)
        self.ln_cnn = nn.LayerNorm([128, 64, 64])
        self.ln_mix = nn.LayerNorm([128, 64, 64])
        self.ln_combined = nn.LayerNorm([256, 64, 64])
        self.illum_estimator = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=4, stride=2), nn.LeakyReLU(0.1),
            nn.Conv2d(128, 64, kernel_size=4, stride=2), nn.LeakyReLU(0.1),
            nn.Flatten(1),
            nn.Linear(64 * 14 * 14, 128), nn.ReLU(),
            nn.Linear(128, illum_bands))

    def forward(self, x, return_fmb_steps=False):
        eps = 1e-7
        abundances, endmembers = self.gmm(x)
        abundances = abundances.to(x.device)
        endmembers = endmembers.to(x.device)

        skip1, skip2, cnn_feature = self.sfe(x)
        cnn_feature = self.ln_cnn(cnn_feature)
        abundances = self.abundance_embed(abundances)
        endmembers = self.endmember_embed(endmembers)
        fmb_out = self.fmb(abundances.permute(0, 2, 3, 1), cnn_feature, endmembers,
                           return_steps=return_fmb_steps)
        feature = self.ln_mix(fmb_out[0])

        reflectance = self.reflectance_decoder(skip1, skip2, feature)
        reflectance = reflectance / reflectance.max(dim=1, keepdim=True)[0] * 255

        combined = self.ln_combined(torch.cat([cnn_feature, feature], dim=1))
        illum = self.illum_estimator(combined)
        illum = illum / illum.max(dim=1, keepdim=True)[0]

        reflectance = reflectance.clamp(0, reflectance.max().item())
        reflectance = torch.where(reflectance == 0, torch.tensor(eps, dtype=reflectance.dtype,
                                                                 device=reflectance.device), reflectance)
        illum = illum.clamp(0, illum.max().item())
        illum = torch.where(illum == 0, torch.tensor(eps, dtype=illum.dtype, device=illum.device), illum)

        recon = reflectance * (illum * 255).unsqueeze(2).unsqueeze(3)
        recon = recon / recon.max(dim=1, keepdim=True)[0]
        out = {'illum': illum, 'recon': recon, 'reflectance': reflectance, 'feature': feature}
        if return_fmb_steps:
            out['fmb_steps'] = fmb_out[2]
        return out
