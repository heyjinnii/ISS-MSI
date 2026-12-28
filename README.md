# ISS-MSI: Illumination Spectrum Estimation for Multispectral Images via Surface Reflectance Modeling and Spatial-Spectral Feature Generation

Official PyTorch implementation of

> **Illumination Spectrum Estimation for Multispectral Images via Surface Reflectance Modeling and Spatial-Spectral Feature Generation**<br>
> Hyejin Oh, Woo-Shik Kim, Sangyoon Lee, YungKyung Park, Je-Won Kang<br>
> CVPR 2025 &nbsp;|&nbsp; [[Paper]](https://openaccess.thecvf.com/content/CVPR2025/html/Oh_Illumination_Spectrum_Estimation_for_Multispectral_Images_via_Surface_Reflectance_Modeling_CVPR_2025_paper.html)

ISS estimates the illumination spectrum of a multispectral (MS) image. A spectral unmixing
(SU) block models surface reflectance with a Gaussian mixture model (endmembers and abundance
maps), a feature mixing block (FMB) fuses these spectral features with CNN features through
cross-attention refined by a GRU, and two decoders estimate the reflectance and the
illumination spectrum in an illumination-reflectance spectra separation (IRSS) framework.

## Contents

- [Installation](#installation)
- [Data preparation](#data-preparation)
- [Pretrained models](#pretrained-models)
- [Evaluation](#evaluation)
- [Training](#training)
- [Visualization](#visualization)
- [Implementation notes](#implementation-notes)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## Installation

```bash
git clone https://github.com/heyjinnii/ISS-MSI.git
cd ISS-MSI
pip install -r requirements.txt      # install the torch build that matches your CUDA first
```

All commands below are run from the repository root. Dataset locations can be set in the
config files or overridden on the command line (`--data.kaust_root ...`).

## Data preparation

### KAUST (training + test) and CAVE (test only)

The illuminant spectra (59 CIE/ISO standard illuminants, 400-700 nm, 31 bands) and the
train/val/test splits used in the paper are included in [`data/`](data/).

1. Download the [KAUST spectral reflectance dataset](https://repository.kaust.edu.sa/handle/10754/670368)
   (Li et al., ICCV 2021; `KAUST_SpectralReflectanceImages_h5.zip`, 409 scenes, 34 bands,
   400-730 nm, of which the first 31 bands are used). Put all `<scene>.h5` files in one
   directory and run
   ```bash
   python tools/prepare_kaust.py --src /path/to/KAUST_h5 --dst datasets/KAUST
   ```
   This masks the white reference tile of the training/validation scenes and writes
   `datasets/KAUST/{masked/train, masked/val, test}`. The corner coordinates of the white
   reference tiles (`data/kaust_white_ref_coords.txt`) were annotated by us.
2. Download the [CAVE multispectral image database](https://www.cs.columbia.edu/CAVE/databases/multispectral/)
   and run
   ```bash
   python tools/prepare_cave.py --src /path/to/CAVE --dst datasets/CAVE/cave_ref.h5
   ```

Test images are relit on the fly: KAUST test = 80 scenes x 11 illuminants (880 images),
CAVE = 32 scenes x 11 illuminants (352 images).

### BeyondRGB

Download the [Beyond RGB dataset](https://github.com/shirawerman/Beyond-RGB) (Glatt et al.,
WACV 2024) and use its official train / validation / test split. The data loader
([`iss/data/beyondrgb.py`](iss/data/beyondrgb.py)) reads six HDF5 files in
`datasets/BeyondRGB/`:

| File | Key | Content |
|---|---|---|
| `beyondRGB_{train,val,test}_image.hdf5` | `clb_<scene>_<illuminant>_NT` (Lab) or `outdoor_<id>_NT` (Field) | 16-channel MS image cube of the scene without color chart (NT), float32 `[484, 646, 16]`, values clipped to `[0, 1023]` |
| `beyondRGB_{train,val,test}_illum.hdf5` | image key + `_L` | measured illuminant spectrum, float32 `[36, 1]`, 380-730 nm in 10 nm steps |

The 16th sensor channel is not used (15 input channels). Split sizes: 1334 / 166 / 168
(test: 121 Lab + 47 Field).

Note: the official release provides raw mosaic MS images (`MIS.h5`, 1936 x 2584) and
spectrometer measurements (`CRI.txt`). Please prepare the 16-channel cubes and illuminant
spectra from the official release in the format above. The processed cubes used in the paper
(produced with the dataset authors' MS processing pipeline) are not distributed with this
repository, so numbers obtained with your own preprocessing can differ from Tab. 2.

## Pretrained models

| Checkpoint | Config | Trained on | Used for |
|---|---|---|---|
| `iss_kaust.pth` | `configs/kaust.yaml` | KAUST | Tab. 1 (KAUST, CAVE) |
| `iss_beyondrgb.pth` | `configs/beyondrgb.yaml` | BeyondRGB | Tab. 2, Tab. S1 |
| `iss_kaust_random.pth` | `configs/kaust_random_finetune.yaml` | KAUST, mixed illuminants | Tab. S4 |
| `iss_recon_fig6.pth` | `configs/kaust_recon_fig6.yaml` | KAUST | reflectance visualization of Fig. 6 only (see notes) |

Download the checkpoints from the [v1.0 release](https://github.com/heyjinnii/ISS-MSI/releases/tag/v1.0)
and place them in `checkpoints/`.

| File | SHA-256 |
|---|---|
| `iss_kaust.pth` | `41f4ac2def5335533a2971c5df99cf37264ce3f360b992f8ae2f72a7207e8a53` |
| `iss_beyondrgb.pth` | `37baa1dce4afff2d129e7cc14eefcc71bd1177b5479c2a6446dcd67aa67968c3` |
| `iss_kaust_random.pth` | `8163e50c7a4ab7461a3144bc5f0c16cc3aa97a9ce863b4cefd74a746989f37d8` |
| `iss_recon_fig6.pth` | `16a6e878ffd427e54e81e175cda078a40c33a7df2f7d3288da3bdfe79977965d` |

## Evaluation

```bash
# Tab. 1: KAUST and CAVE
python tools/test.py --config configs/kaust.yaml --ckpt checkpoints/iss_kaust.pth --test_set kaust cave

# Tab. 2 / Tab. S1: BeyondRGB (Lab and Field are reported separately)
python tools/test.py --config configs/beyondrgb.yaml --ckpt checkpoints/iss_beyondrgb.pth --test_set beyondrgb

# Tab. S4: random mixtures of two illuminants
python tools/test.py --config configs/kaust_random_finetune.yaml --ckpt checkpoints/iss_kaust_random.pth \
    --test_set kaust_random cave_random
```

`tools/test.py` writes per-image angular errors to `outputs/<config>/test/<test_set>_results.csv`
and prints mean, standard deviation and quartiles (`tools/eval_stats.py` recomputes them from a CSV).
Keep the default `--batch_size 50` (see notes).

Mean angular error (degrees; std in parentheses) in the paper and with this code and the
released checkpoints:

| Dataset | Paper | This repository |
|---|---|---|
| KAUST (Tab. 1) | 5.55 (3.29) | 5.55 (3.29) |
| CAVE (Tab. 1) | 5.93 (3.90) | 5.93 (3.90) |
| BeyondRGB Lab (Tab. 2) | 3.65 (2.72) | 3.65 (2.72) |
| BeyondRGB Field (Tab. 2) | 5.97 (3.90) | 5.97 (3.90) |
| KAUST random mixtures (Tab. S4) | 6.25 | 6.21 |
| CAVE random mixtures (Tab. S4) | 6.52 | 6.19 |

The standard test sets reproduce the paper numbers image by image. The random-mixture test
lists of Tab. S4 could not be recovered (see notes), so the released seeded lists give
slightly different numbers. For BeyondRGB the table lists the sample standard deviation
(`sample std` in the output).

## Training

```bash
# KAUST model (1500 epochs, batch 50)
python tools/train.py --config configs/kaust.yaml

# BeyondRGB model (1500 epochs, batch 50, gradient accumulation 4)
python tools/train.py --config configs/beyondrgb.yaml

# Mixed-illuminant model: fine-tune the KAUST model for 300 epochs
python tools/train.py --config configs/kaust_random_finetune.yaml --train.init_checkpoint checkpoints/iss_kaust.pth
```

Before the first epoch the GMM of the SU block is fitted with EM on the training images and
saved to `model.gmm_params` (or loaded if the file exists). To start from exactly the GMM
parameters of a released model, export them first:

```bash
python tools/fit_gmm.py --config configs/kaust.yaml --from_ckpt checkpoints/iss_kaust.pth
```

Checkpoints are written to `outputs/<config>/` (`best.pt`: lowest validation loss,
`last.pt`: for `--resume`). The test sets are not used during training. Convert a training
checkpoint to a release checkpoint with `tools/convert_checkpoint.py`.

## Visualization

```bash
# estimated vs. ground-truth illuminant spectra (Fig. 5 / Fig. S1 style)
python tools/test.py --config configs/beyondrgb.yaml --ckpt checkpoints/iss_beyondrgb.pth --test_set beyondrgb --save_outputs
python tools/vis/plot_illum.py --outputs outputs/beyondrgb/test/beyondrgb_outputs.h5

# reconstructed surface reflectance (Fig. 6 style)
python tools/test.py --config configs/kaust_recon_fig6.yaml --ckpt checkpoints/iss_recon_fig6.pth --test_set kaust cave --save_outputs
python tools/vis/recon_reflectance.py --outputs outputs/kaust_recon_fig6/test/kaust_outputs.h5
```

## Implementation notes

These details are not all spelled out in the paper but are needed to reproduce the results.

- **Loss.** All models were trained with `L = 1.0 * L_AE + 0.5 * (L1 + MSE)`, where L1 and MSE
  are computed between the input image and the reconstruction `I_hat = R_hat * L_hat`
  (Eq. 14 of the paper lists only the L1 term). The Fig. 6 model uses `0.2 * L_AE + 1.0 * (L1 + MSE)`.
- **GMM / SU block.** The GMM parameters are fitted once with EM (scikit-learn, full
  covariance, `random_state=42`) and then frozen; only the layers on top of the GMM outputs
  (`W_e`, `W_u` in Eq. 6) are trained. The GMM parameters are stored for 50 *batch slots*:
  one GMM is fitted per training image and the fits are averaged into 50 groups, and the
  i-th image of a mini-batch uses slot i. The released numbers were therefore obtained with
  test batch size 50 and the image order of the list files in `data/splits/`; other batch
  sizes or orders give slightly different results (e.g. 4.301 vs. 4.302 mean angular error
  on the BeyondRGB test set with batch size 30 vs. 50).
- **KAUST split.** Scenes: 320 training, 9 validation, 80 test (`data/splits/kaust_*_scenes.txt`).
  Illuminants: 47 training, 2 validation (FL2, FL3.9), 9 test; the standard test sets use the
  9 test and 2 validation illuminants (11 per scene). See [`data/illuminants/`](data/illuminants/README.md).
- **Mixed illuminants (Sec. S4).** Training uses 0.5/0.5 mixtures of two training illuminants;
  testing uses p * L1 + (1 - p) * L2 with p in {0.3, ..., 0.7}. The mixtures used in the paper
  were drawn without a fixed seed; the lists in `data/splits/*_random_test.txt` were generated
  with `tools/make_random_illum_lists.py --seed 0`, so results can differ slightly from Tab. S4.
- **Fig. 6 model.** The reflectance maps of Fig. 6 were produced with a variant of ISS
  (`iss_recon`, [`iss/models/iss_recon.py`](iss/models/iss_recon.py)): its reflectance decoder is a
  U-Net style decoder that also receives the intermediate SFE features through skip
  connections, and it was trained with the reconstruction-weighted loss above. It is provided
  for the reflectance visualization only; its illumination accuracy is lower than that of the
  main model (mean angular error 6.17 on KAUST and 6.49 on CAVE with the standard test sets).
  The released file is the final best checkpoint of the training run used for Fig. 6; the
  figure itself was rendered from an intermediate checkpoint of that run, so regenerated
  reflectance maps can differ slightly from the paper.
- **Input size.** The network expects 256 x 256 inputs. Training images are random-scale
  crops resized to 256 x 256; validation and test images are resized to 256 x 256.

## Repository layout

```
configs/              experiment configs (KAUST, BeyondRGB, mixed illuminants, Fig. 6 model)
data/splits/          scene / image lists (evaluation order)
data/illuminants/     illuminant spectra (colour-science)
iss/models/           ISS network, GMM-based SU block, Fig. 6 variant
iss/data/             KAUST / CAVE / BeyondRGB datasets
iss/engine.py         training and evaluation loops
tools/                train / test / data preparation / GMM fitting / statistics / visualization
```

## Citation

```bibtex
@InProceedings{Oh_2025_CVPR,
    author    = {Oh, Hyejin and Kim, Woo-Shik and Lee, Sangyoon and Park, YungKyung and Kang, Je-Won},
    title     = {Illumination Spectrum Estimation for Multispectral Images via Surface Reflectance Modeling and Spatial-Spectral Feature Generation},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2025}
}
```

## Acknowledgements

We use the KAUST, CAVE and Beyond RGB datasets, the illuminant data of
[colour-science](https://www.colour-science.org/), and an adaptation of
[pytorch-cosine-annealing-with-warmup](https://github.com/katsura-jp/pytorch-cosine-annealing-with-warmup) (MIT).

## License

The code and the released checkpoints are licensed under the [MIT License](LICENSE).
`iss/scheduler.py` is adapted from
[pytorch-cosine-annealing-with-warmup](https://github.com/katsura-jp/pytorch-cosine-annealing-with-warmup)
(MIT, Copyright (c) 2022 Naoki Katsura). The KAUST, CAVE and Beyond RGB datasets are subject
to their own terms of use.
