# Illuminant spectra

All spectra are CIE / ISO standard illuminants from the
[colour-science](https://www.colour-science.org/) package (`colour.SDS_ILLUMINANTS`,
BSD-3-Clause), sampled at 400-700 nm in 10 nm steps (31 bands). Each file stores one
dataset per illuminant with shape `[31, 1]`.

| File | # | Used for |
|---|---|---|
| `Colour_illum.hdf5` | 59 | all available illuminants |
| `KAUST_train_illum.hdf5` | 47 | training (KAUST) |
| `KAUST_val_illum.hdf5` | 2 | validation: FL2, FL3.9 |
| `KAUST_test_illum.hdf5` | 9 | test illuminants: A, B, E, FL3, FL3.14, FL3.15, FL10, ISO 7589 Photographic Daylight, ISO 7589 Sensitometric Studio Tungsten |
| `KAUST_test_val_illum.hdf5` | 11 | standard test sets of Tab. 1 (test + validation illuminants) |

`LED-B4` is the only illuminant of `Colour_illum.hdf5` that is not used.
