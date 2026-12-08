# Data

The images are not distributed with this repository. They are patient data and are shared only under the
data-use agreement that governs the cohort. Place the files here (or set `LNPFM_DATA` / `LNPFM_HDF5`, see
`analysis/core/paths.py`).

The cohort is 9,674 glomerular crops (1,907 proliferative, 19.7%) from 78 lupus nephritis biopsies at three
centers. Each biopsy was stained with H&E, PAS, trichrome or Jones silver.

## Files the code expects

| Path | Used by |
|---|---|
| `data/images_224_new.hdf5` | every experiment (`LNPFM_HDF5`; `hdf5_path` in `configs/`) |
| `data/images_384_new.hdf5`, `images_512.hdf5`, `images_1024.hdf5` | sources for the input-resolution study (`analysis/resolution/common.py`) |
| `data/resolution/{r384,r512,up512,r224b}.h5` | written by `python -m resolution.prepare_data` |

All files hold the same glomeruli in the same row order.

## HDF5 contents

- `images`: the crops (uint8, N x size x size x 3)
- `labels/class`: 0 = non-proliferative, 1 = proliferative
- `labels/wsi`: integer slide label
- `meta/`: `biopsy_id`, `center`, `stain_str`, `stain_compressed`, `section_level`, `age`, `sex`
- `meta_vocab/`: the names behind the integer codes, including case names, so the file is controlled data

## Building the HDF5 from the annotation export

1. `python data_prep/create_hdf5.py --export <export.ndjson> --size 224 --out data/images_224_new.hdf5` downloads
   every classified crop of the Labelbox export (excluding "Indeterminate" crops and crops without an image), in
   export order, and writes `images`, `labels/class` and `labels/wsi`.
2. `python data_prep/derive_metadata.py --export <export.ndjson> --write-meta data/images_224_new.hdf5` adds `meta/`
   and `meta_vocab/`. The original metadata step is not available; this script reconstructs it, deriving each
   field from the slide file name of each crop:
   - case name -> `biopsy_id`, coded in the order the cases first appear in the export;
   - file-name prefix -> `center`;
   - stain token -> `stain_str` and `stain_compressed`;
   - section number after the stain token -> `section_level` (-1 when absent; not used by the benchmark).
   Age and sex are not in the export; they come from a controlled per-biopsy table (`biopsy,age,sex`).
3. `python data_prep/derive_metadata.py --export <export.ndjson> --check <file>` confirms that a file matches the
   export (crop count, order, labels, slides and every metadata field), and
   `python data_prep/check_image_alignment.py data/images_224_new.hdf5 data/images_{384,512,1024}_new.hdf5` confirms that
   row *i* shows the same glomerulus at every resolution.

The signed image URLs in an export expire, so a fresh download needs a new export of the Labelbox project.

## Splits

The splits are generated, not stored. `python -m benchmark lock` rebuilds them deterministically from
`images_224_new.hdf5` into `runs/benchmark/configs/`; the five-fold step adds `fold_splits_5fold.json`:

| File | Content |
|---|---|
| `fold_splits.json` | locked split: 66 development / 12 held-out biopsies (1,707 glomeruli), plus the 3 development folds used for depth selection |
| `fold_splits_5fold.json` | the five biopsy-grouped development folds used for the reported models |
| `fold_manifest.csv`, `inner_fold_manifest.csv` | biopsy-to-fold assignment |
| `leakage_audit.json` | check that no biopsy appears in more than one partition |

Biopsies are integer-coded (0–77) and glomeruli are HDF5 row indices. The CNN baselines use their own
biopsy-grouped five-fold split of the development biopsies (`fold_grouping: biopsy` in
`configs/FMs/grouped/*.yaml`).

## Sensitive information

Do not publish the export (signed storage URLs, slide file names with acquisition time stamps, annotator e-mail
addresses), the HDF5 files (case names, center, stain, age and sex per glomerulus), or any per-glomerulus output
of the pipeline (`runs/**/predictions/*.csv.gz`, training JSONs under `metrics/`, evaluation JSONs).
