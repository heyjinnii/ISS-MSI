"""ISS network (Fig. 2): SFE + learnable SU block + feature mixing block (FMB) + decoders.

Module names follow the paper:
    sfe                 spatial feature extractor (3 conv layers)
    gmm                 GMM-based spectral unmixing (fixed after EM fitting)
    abundance_embed     W_u in Eq. (6)
    endmember_embed     W_e in Eq. (6)
    fmb                 feature mixing block with cross-attention + GRU (Alg. 1)
    reflectance_decoder 3 transposed convolutions -> R_hat
    illum_estimator     conv + linear layers -> L_hat
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gmm import BatchImageGMM


class FeatureMixingBlock(nn.Module):
    """SU-CNN feature mixing block (Sec. 3.3, Algorithm 1).

    Q = W_q F_n (CNN features), K = W_k E, V = W_v E (endmembers),
    A = softmax(Q K^T * scale + U) with U the embedded abundance map,
    F_{n+1} = F_n' + MLP(F_n'),  F_n' = GRU(F_n, A V).
    """

    def __init__(self, spectral_dim, hidden_dim=128, iters=6, eps=1e-8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.iters = iters
        self.eps = eps
        self.scale = hidden_dim ** (-0.5)

        self.to_q = nn.Linear(hidden_dim, hidden_dim)
        self.to_k = nn.Linear(spectral_dim, hidden_dim)
        self.to_v = nn.Linear(spectral_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, spectral_dim),
            nn.ReLU(inplace=True),
            nn.Linear(spectral_dim, hidden_dim))
        self.norm_inputs = nn.LayerNorm(spectral_dim)
        self.norm_slots = nn.LayerNorm(hidden_dim)
        self.norm_mlp = nn.LayerNorm(hidden_dim)

    def forward(self, abundance_map, cnn_feature, endmembers, return_steps=False):
        """
        abundance_map: [B, h, w, K]   embedded abundances U
        cnn_feature:   [B, D, h, w]   F_cnn
        endmembers:    [B, K, C]      embedded endmembers E
        Returns the refined feature F_N [B, D, h, w] and the last attention map [B, K, h, w].
        """
        B, h, w, K = abundance_map.shape
        abundance_map = abundance_map.reshape(B, h * w, K)
        cnn_feature = cnn_feature.permute(0, 2, 3, 1).reshape(B, -1, self.hidden_dim)

        endmembers = self.norm_inputs(endmembers)
        key = self.to_k(endmembers)
        value = self.to_v(endmembers)

        feat = self.to_q(cnn_feature)
        steps = []
        for i in range(self.iters):
            feat_prev = feat
            if return_steps:
                steps.append(feat_prev)
            feat = self.norm_slots(feat)
            query = feat if i == 0 else self.to_q(feat)
            attn = torch.einsum('bhd,bkd->bhk', query, key) * self.scale
            attn = F.softmax(attn + abundance_map, dim=-1) + self.eps
            updates = torch.einsum('bhk,bkd->bhd', attn, value)
            feat = self.gru(feat_prev.reshape(-1, self.hidden_dim), updates.reshape(-1, self.hidden_dim))
            feat = feat.reshape(B, -1, self.hidden_dim)
            feat = feat + self.mlp(self.norm_mlp(feat))

        out = feat.reshape(B, h, w, self.hidden_dim).permute(0, 3, 1, 2)
        attn = attn.reshape(B, h, w, K).permute(0, 3, 1, 2)
        if return_steps:
            steps.append(feat)
            steps = [s.reshape(B, h, w, self.hidden_dim).permute(0, 3, 1, 2) for s in steps]
            return out, attn, steps
        return out, attn


class ISS(nn.Module):
    """Illumination spectrum estimation network.

    Args:
        in_channels: number of input MS channels (31 for KAUST/CAVE, 15 for BeyondRGB).
        n_endmembers: K, number of GMM components / endmembers.
        num_iters: N, refinement steps of the FMB.
        illum_bands: number of predicted illuminant bands (31 for KAUST/CAVE,
            36 = 380-730 nm for BeyondRGB). If it differs from ``in_channels`` the
            illuminant is linearly resampled to ``in_channels`` bands for the image
            reconstruction I_hat = R_hat * L_hat.
        gmm_slots: number of GMM parameter slots (= training batch size, 50).
    The network expects 256x256 inputs (LayerNorm shapes are fixed).
    """

    def __init__(self, in_channels=31, n_endmembers=5, num_iters=6, illum_bands=None, gmm_slots=50):
        super().__init__()
        illum_bands = illum_bands or in_channels
        self.in_channels = in_channels
        self.illum_bands = illum_bands
        self.n_endmembers = n_endmembers

        self.sfe = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=1, stride=1), nn.LeakyReLU(0.1),
            nn.Conv2d(32, 64, kernel_size=2, stride=2), nn.LeakyReLU(0.1),
            nn.Conv2d(64, 128, kernel_size=2, stride=2), nn.LeakyReLU(0.1))
        self.gmm = BatchImageGMM(n_endmembers, in_channels, gmm_slots)
        self.fmb = FeatureMixingBlock(in_channels, hidden_dim=128, iters=num_iters)
        self.abundance_embed = nn.Sequential(
            nn.Conv2d(n_endmembers, n_endmembers, kernel_size=4, stride=4), nn.LeakyReLU(0.1))
        self.endmember_embed = nn.Sequential(
            nn.Linear(in_channels, in_channels), nn.LeakyReLU(0.1))
        self.reflectance_decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 36, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(36, in_channels, kernel_size=1))
        self.ln_cnn = nn.LayerNorm([128, 64, 64])
        self.ln_mix = nn.LayerNorm([128, 64, 64])
        self.ln_combined = nn.LayerNorm([256, 64, 64])
        self.illum_estimator = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=4, stride=2), nn.LeakyReLU(0.1),
            nn.Conv2d(128, 64, kernel_size=4, stride=2), nn.LeakyReLU(0.1),
            nn.Flatten(1),
            nn.Linear(64 * 14 * 14, 128), nn.ReLU(),
            nn.Linear(128, illum_bands))

    def _illum_for_recon(self, illum_raw, illum):
        """Illuminant used for I_hat. Resampling is applied to the raw head output (as trained)."""
        if self.illum_bands == self.in_channels:
            return illum
        illum_c = F.interpolate(illum_raw.unsqueeze(1).unsqueeze(1), size=(1, self.in_channels),
                                mode='bilinear', align_corners=True)
        illum_c = illum_c.squeeze(1).squeeze(1)
        return illum_c / illum_c.max(dim=1, keepdim=True)[0]

    def forward(self, x, return_fmb_steps=False):
        """x: [B, C, 256, 256], max-normalized MS image.

        Returns a dict with
            illum        [B, illum_bands] estimated illuminant (max-normalized)
            recon        [B, C, H, W]     reconstructed image I_hat (max-normalized)
            reflectance  [B, C, H, W]     reconstructed reflectance R_hat
            feature      [B, 128, H/4, W/4] refined spatial-spectral feature F_N
        """
        abundances, endmembers = self.gmm(x)
        abundances = abundances.to(x.device)
        endmembers = endmembers.to(x.device)

        cnn_feature = self.ln_cnn(self.sfe(x))
        abundances = self.abundance_embed(abundances)
        endmembers = self.endmember_embed(endmembers)
        fmb_out = self.fmb(abundances.permute(0, 2, 3, 1), cnn_feature, endmembers,
                           return_steps=return_fmb_steps)
        feature = self.ln_mix(fmb_out[0])

        reflectance = self.reflectance_decoder(feature)
        reflectance = reflectance / reflectance.max(dim=1, keepdim=True)[0] * 255

        combined = self.ln_combined(torch.cat([cnn_feature, feature], dim=1))
        illum_raw = self.illum_estimator(combined)
        illum = illum_raw / illum_raw.max(dim=1, keepdim=True)[0]

        recon = reflectance * (self._illum_for_recon(illum_raw, illum) * 255).unsqueeze(2).unsqueeze(3)
        recon = recon / recon.max(dim=1, keepdim=True)[0]
        out = {'illum': illum, 'recon': recon, 'reflectance': reflectance, 'feature': feature}
        if return_fmb_steps:
            out['fmb_steps'] = fmb_out[2]
        return out
