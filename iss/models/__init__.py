import torch

from .gmm import BatchImageGMM, average_params, fit_gmm_params
from .iss import ISS, FeatureMixingBlock
from .iss_recon import ISSRecon

MODELS = {'iss': ISS, 'iss_recon': ISSRecon}

# Parameter-name prefixes used in the original research code -> names used here.
LEGACY_PREFIXES = {
    'feature_extractor.': 'sfe.',
    'UnmixingWithCrossAttn.': 'fmb.',
    'abundances_embedding.': 'abundance_embed.',
    'endmembers_embedding.': 'endmember_embed.',
    'hs_decoder.': 'reflectance_decoder.',
    'LN_cnn.': 'ln_cnn.',
    'LN_mixing.': 'ln_mix.',
    'LN_combined.': 'ln_combined.',
    'illum_estimation.': 'illum_estimator.',
}


def build_model(cfg):
    m = cfg['model']
    return MODELS[m.get('name', 'iss')](
        in_channels=m['in_channels'],
        n_endmembers=m['n_endmembers'],
        num_iters=m['num_iters'],
        illum_bands=m.get('illum_bands'),
        gmm_slots=m.get('gmm_slots', 50))


def convert_state_dict(state_dict):
    """Strip DataParallel prefixes and rename legacy parameter names."""
    out = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            k = k[len('module.'):]
        for old, new in LEGACY_PREFIXES.items():
            if k.startswith(old):
                k = new + k[len(old):]
                break
        out[k] = v
    return out


def extract_state_dict(ckpt):
    for key in ('model', 'model_state_dict', 'state_dict'):
        if isinstance(ckpt, dict) and key in ckpt:
            return ckpt[key]
    return ckpt


def load_weights(model, path, map_location='cpu', strict=True):
    ckpt = torch.load(path, map_location=map_location)
    state_dict = convert_state_dict(extract_state_dict(ckpt))
    model.load_state_dict(state_dict, strict=strict)
    return ckpt
