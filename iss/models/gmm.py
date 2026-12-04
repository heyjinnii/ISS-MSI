"""Gaussian-mixture spectral unmixing used by the SU block (Sec. 3.2, Eqs. 4-5).

The GMM parameters {pi*, mu*, Sigma*} are fitted once with EM (scikit-learn) on the
training images and then kept fixed; only the layers on top of the GMM outputs
(W_e, W_u in Eq. 6) are learned.

Implementation note: the parameters are stored per *batch slot* with shape
``(num_slots, K, ...)`` (``num_slots = 50`` in all paper experiments). The i-th image
of a mini-batch uses the GMM of slot i. Keep the test batch size at 50 and the image
order fixed to reproduce the reported numbers exactly.
"""
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, MultivariateNormal


def average_params(param_list, num_groups):
    """Average a list of per-image GMM parameters into ``num_groups`` contiguous groups."""
    param_array = np.array(param_list)
    group_size, remainder = divmod(len(param_array), num_groups)
    result, start = [], 0
    for i in range(num_groups):
        end = start + group_size + (1 if i < remainder else 0)
        result.append(param_array[start:end].mean(axis=0))
        start = end
    return np.array(result)


class BatchImageGMM(nn.Module):
    """Per-slot full-covariance GMM that returns abundances (Eq. 5) and endmembers (mu*)."""

    def __init__(self, n_endmembers, n_channels, num_slots=50):
        super().__init__()
        self.n_endmembers = n_endmembers
        self.n_channels = n_channels
        self.num_slots = num_slots
        self.mix_weights = nn.Parameter(torch.ones(num_slots, n_endmembers))
        self.endmembers = nn.Parameter(torch.randn(num_slots, n_endmembers, n_channels))
        self.covs = nn.Parameter(
            torch.eye(n_channels).unsqueeze(0).unsqueeze(0).repeat(num_slots, n_endmembers, 1, 1))

    # ------------------------------------------------------------------ params
    def set_params(self, mix_weights, endmembers, covs):
        with torch.no_grad():
            self.mix_weights.data = torch.as_tensor(mix_weights).float()
            self.endmembers.data = torch.as_tensor(endmembers).float()
            self.covs.data = torch.as_tensor(covs).float()

    def load_params(self, path):
        with open(path, 'rb') as f:
            p = pickle.load(f)
        self.set_params(p['mix_weights'], p['endmembers'], p['covs'])

    def save_params(self, path):
        p = {'mix_weights': self.mix_weights.detach().cpu().numpy(),
             'endmembers': self.endmembers.detach().cpu().numpy(),
             'covs': self.covs.detach().cpu().numpy()}
        with open(path, 'wb') as f:
            pickle.dump(p, f)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False

    # ----------------------------------------------------------------- forward
    @staticmethod
    def condition_covariance(cov, floor=1e-5):
        """Symmetrise and clip eigenvalues so that the covariance is positive definite."""
        n = cov.size(0)
        cov = (cov + cov.transpose(-2, -1)) / 2
        try:
            L, Q = torch.linalg.eigh(cov)
            L = torch.clamp(L, min=floor)
            cov_conditioned = Q @ torch.diag(L) @ Q.transpose(-2, -1)
            return (cov_conditioned + cov_conditioned.transpose(-2, -1)) / 2
        except RuntimeError:
            return cov + torch.eye(n, device=cov.device) * 1e-2

    def get_abundances(self, x):
        """Posterior responsibilities gamma_k(x) for every pixel. x: [B, C, H, W] -> [B, K, H, W]."""
        B, C, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        mix_weights = F.softmax(self.mix_weights[:B], dim=-1)
        endmembers = self.endmembers[:B]
        covs = self.covs[:B]
        abundances = []
        for b in range(B):
            mix = Categorical(mix_weights[b])
            conditioned = torch.stack(
                [self.condition_covariance(covs[b, k]) for k in range(self.n_endmembers)])
            comp = MultivariateNormal(endmembers[b], covariance_matrix=conditioned)
            log_probs = comp.log_prob(x_flat[b].unsqueeze(1)) + mix.logits.unsqueeze(0)
            abundance = torch.softmax(log_probs, dim=1)
            abundances.append(abundance.reshape(H, W, self.n_endmembers).permute(2, 0, 1))
        return torch.stack(abundances)

    def forward(self, x):
        """Returns abundances [B, K, H, W] and endmembers [B, K, C]."""
        B = x.shape[0]
        return self.get_abundances(x), self.endmembers[:B]


def fit_gmm_params(images, n_endmembers, num_slots=50, random_state=42):
    """Fit one full-covariance GMM per image with EM and average them into ``num_slots`` groups.

    Args:
        images: iterable of arrays shaped [C, H, W] (in loading order).
    Returns:
        dict with ``mix_weights`` [S, K], ``endmembers`` [S, K, C], ``covs`` [S, K, C, C].
    """
    from sklearn.mixture import GaussianMixture

    weights, means, covs = [], [], []
    for img in images:
        img = np.asarray(img)
        C = img.shape[0]
        gmm = GaussianMixture(n_components=n_endmembers, covariance_type='full',
                              random_state=random_state)
        gmm.fit(img.reshape(C, -1).T)
        weights.append(gmm.weights_)
        means.append(gmm.means_)
        covs.append(gmm.covariances_)
    if len(weights) < num_slots:
        raise ValueError('need at least %d training images to fill all GMM slots, got %d'
                         % (num_slots, len(weights)))
    return {'mix_weights': average_params(weights, num_slots),
            'endmembers': average_params(means, num_slots),
            'covs': average_params(covs, num_slots)}
