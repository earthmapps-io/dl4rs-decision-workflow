# From Application to Evidence: A Decision Workflow for Deep Learning in Remote Sensing

Code for the case studies of the tutorial paper *From Application to Evidence: A Decision Workflow for Deep Learning
in Remote Sensing* (submitted to IEEE Geoscience and Remote Sensing Magazine).

The data and the trained models of the case studies are in the Hugging Face collection
[earthmapps/from-application-to-evidence-dl-workflow-for-rs](https://huggingface.co/collections/earthmapps/from-application-to-evidence-dl-workflow-for-rs-6b1d28706ee9f6ffa7f3ad0d).
This repository contains the code of the tree case study, in `cs1_multispectral_drone/`, and of the crop case
study, in `cs2_crop_timeseries/`. The two have separate Python environments.

## Tree case study

Individual trees are detected in RGB and multispectral (MS) UAV orthomosaics of four areas in northern Senegal
(AOI7, AOI8, AOI9, AOI10). Each area is held out once (leave-one-area-out, folds F7 to F10), with three seeds per
fold. Two experiments share the data, the folds and the evaluation:

- **Tree-Task**: D-FINE-S fine-tuned on the RGB image, on the MS image, and on both (RGB + MS, fused on feature maps
  at the same ground position; no image is resampled).
- **Tree-FM**: a frozen DINOv3 ViT-L/16 backbone (pretrained on satellite images) with the same detection head, on
  the RGB image.

Models are compared on the merged tree maps of the held-out areas (average precision, and F1, precision, recall and
count ratio at the threshold chosen on validation maps), with a paired bootstrap over 25 m cells. Scores on
non-overlapping tiles are a complement.

### Data and models

| | Hugging Face repository | Revision used by the code | Size |
|---|---|---|---|
| Dataset | [earthmapps/dl-workflow-cs1-tree-data](https://huggingface.co/datasets/earthmapps/dl-workflow-cs1-tree-data) | `0a3de3b5f87f` | 49.5 GB |
| Tree-Task checkpoints (36) | [earthmapps/dl-workflow-cs1-tree-task](https://huggingface.co/earthmapps/dl-workflow-cs1-tree-task) | `803cc5a5073c` | 1.9 GB |
| Tree-FM checkpoints (12, trained layers) | [earthmapps/dl-workflow-cs1-tree-fm](https://huggingface.co/earthmapps/dl-workflow-cs1-tree-fm) | `4f6aff6f4ed8` | 0.85 GB |

The dataset holds, per area, `<aoi>/<aoi>_rgb.tif` (Red, Green, Blue, Alpha; uint8), `<aoi>/<aoi>_ms.tif` (Green,
Red, RedEdge, NIR, Alpha; uint16) and `<aoi>/<aoi>_annotations.gpkg` (layer `trees`: one box per field record with
`role` reference or ignore and its visibility in each image; layer `survey_area`). Coordinates are local metres
without a coordinate reference system. The two images of an area have different pixel sizes and are never resampled.

The code also downloads pretrained weights from their own repositories: `ustc-community/dfine-small-coco`
(Apache-2.0; `dfine-large-coco` for D-FINE-L) and, for Tree-FM, `facebook/dinov3-vitl16-pretrain-sat493m`. The
DINOv3 weights are gated (DINOv3 License): request access on its page and log in with `hf auth login`.

The published checkpoints are those of the 48 runs of the main results. The additional experiments of the
supplement (D-FINE-L, partial fine-tuning of the DINOv3 backbone) are reproduced by training (step 2b).

### Installation

Python 3.11. Install PyTorch (torch and torchvision) for your CUDA version, then

```bash
pip install -r cs1_multispectral_drone/requirements.txt
```

`transformers` must be version 4.56.2: the D-FINE loss in `src/detection/dfine.py` is written against it.

### Compute and storage

- Dataset 49.5 GB; the tile build adds about 90 GB (36,190 tiles).
- Training (one NVIDIA B200 per run in the paper): 1.1 to 1.8 hours per Tree-Task run and 1.9 hours per Tree-FM run.
  Peak GPU memory was about 146 GB for RGB and RGB + MS (batches of 32 tiles), 38 GB for MS and 140 GB for Tree-FM
  (batches of 16). The paper has 48 runs: 3 inputs × 4 folds × 3 seeds for Tree-Task and 4 folds × 3 seeds for
  Tree-FM. A smaller `batch_size` is a change of the training settings.
- Maps from the published checkpoints need no training. Inference took up to 4.7 GB of GPU memory at batches of 8
  tiles; the maps use the batch size of the run (32 tiles, 16 for Tree-FM), or that of `--batch-size` of
  `evaluate.py` and `export_matches.py` on a GPU with less memory (every tile is predicted on its own, so the results
  are the same up to rounding).

### Reproducing the results

Run everything from `cs1_multispectral_drone/`. Paths are given on the command line or through `CS1_DATA_DIR` (the
dataset folder), `CS1_TILES_ROOT` (the tile build) and `CS1_RESULTS_ROOT` (run folders, default `results/`).

**1. Data**

```bash
python scripts/download_data.py --out $CS1_DATA_DIR                   # or use an existing copy of the dataset
python scripts/prepare_data.py --data $CS1_DATA_DIR --out $CS1_TILES_ROOT --workers 8
```

`prepare_data.py` cuts the orthomosaics into native-resolution tiles of about 5 m (768 px, 544 px in AOI10; 50 %
overlap) and writes the leave-one-area-out folds. Validation tiles come from 75 m blocks inside the training areas,
separated from the training tiles by 10 m. Three small files in `manifests/` fix what cannot be derived from the
published boxes: the validation blocks, the label of every record in every tile (made from the crown outlines of
the field survey) and the split of every record.

**2a. Maps from the published checkpoints (no training)**

```bash
python scripts/fetch_checkpoints.py --tiles-root $CS1_TILES_ROOT --out $CS1_RESULTS_ROOT
python scripts/evaluate.py --run $CS1_RESULTS_ROOT/<run id> --split val --map-config configs/map_v1.yaml
python scripts/evaluate.py --run $CS1_RESULTS_ROOT/<run id> --map-config configs/map_v1.yaml
```

The first call of `evaluate.py` makes the validation map of the run and freezes its threshold; the second scores the
held-out area once. `published_metrics.json` in each run folder holds the paper's scores of that run.

**2b. Training**

```bash
# Tree-Task: configs dfine_rgb_v1, dfine_ms_v1, dfine_fusion_v1; folds F7 F8 F9 F10; seeds 0 1 2
python scripts/train.py --config configs/dfine_rgb_v1.yaml --fold F7 --seed 0 --map-config configs/map_v1.yaml
# Tree-FM: folds F7 F8 F9 F10; seeds 0 1 2
python scripts/train_fm.py --fold F7 --seed 0 --map-config configs/map_v1.yaml
# held-out map of a trained run, once
python scripts/evaluate.py --run $CS1_RESULTS_ROOT/<run id> --map-config configs/map_v1.yaml
```

Both training scripts end with the validation map and the frozen threshold. The additional experiments are the
same commands with other settings: D-FINE-L with
`--set model_size=l --set learning_rate=0.00025 --set backbone_learning_rate=0.0000125 --set weight_decay=0.000125`
(the tables of step 3 for it: `make_tables.py ... --size l`), and partial fine-tuning of the last four blocks of the
DINOv3 backbone with `train_fm.py --set finetune=partial` (compared with the frozen backbone by
`bootstrap_maps.py ... --pair "fm_v1 dinov3_sat_vitl16_partial" "fm_v1 dinov3_sat_vitl16_frozen"`).

**3. Tables and figure**

```bash
python scripts/bootstrap_maps.py --results $CS1_RESULTS_ROOT --split test --cell-factor 1 2 4
python scripts/export_matches.py --results $CS1_RESULTS_ROOT                      # tile-level scores
python scripts/bootstrap_tiles.py --matches $CS1_RESULTS_ROOT/matches --block-tiles 5 1 10
python scripts/benchmark_inference.py --results $CS1_RESULTS_ROOT                 # inference time
python scripts/cost_table.py --matches $CS1_RESULTS_ROOT/matches
python scripts/make_tables.py --maps $CS1_RESULTS_ROOT/summary_maps --tiles $CS1_RESULTS_ROOT/summary_tiles \
    --cost $CS1_RESULTS_ROOT/summary_tiles/cost_table.csv --out tables
python scripts/fig_map_main.py --maps $CS1_RESULTS_ROOT/summary_maps --out figures
```

`bootstrap_maps.py` writes the per-area scores, the paired differences with their 95 % intervals (2,000 draws of
25 m cells within the areas, the same draws for all models), the spread between seeds (`seed_std`, and `seed_se`
for a difference) and the number of areas in which a model scored higher; `--cell-factor` repeats it for 50 m and
100 m units (`summary_maps/*_cell50.csv`, `*_cell100.csv`), as `--block-tiles` does for blocks of 1 and 10 tiles,
5 m and 50 m (`summary_tiles/*_block1.csv`, `*_block10.csv`). `make_tables.py` writes the map table, the table of
paired differences and the tile table; `fig_map_main.py` the main figure. The other figures of the case study
(imagery, examples of the maps) were drawn from the orthomosaics and the tree maps (`predictions_test.gpkg`)
outside this code.

**A quick check on a CPU**

```bash
python scripts/prepare_data.py --data $CS1_DATA_DIR --out <small build> --subset 160
python scripts/train.py --fold F9 --smoke --device cpu --tiles-root <small build> --map-config configs/map_v1.yaml
```

This runs every step on a few tiles in minutes. Its scores mean nothing.

### What a run folder holds

`results/<run id>/`: `config.json` (the settings, the versions and the hashes of code and data), `best.pt`,
`train_log.csv`, `eval_log.csv`, `summary.json`, `threshold.json` (threshold and merge rule, chosen on the
validation map), `metrics.csv` (seed, split, metric, value), and per split the tree map `predictions_<split>.gpkg`,
the matches per tree `matches_<split>.parquet` and the counts per 25 m cell.

### Code

- `scripts/`: the entry points named above.
- `src/tiling/`: tile index, labels per tile and folds. `src/detection/`: samples, D-FINE with the ignore-aware
  loss (`dfine.py`), the RGB + MS fusion (`fusion.py`), training loop (`engine.py`), map-level inference, merging and
  scoring (`map_eval.py`, `merge.py`, `metrics.py`), bootstrap (`bootstrap.py`, `map_scores.py`). `src/fm/`: the
  DINOv3 backbone and its adapter.
- `configs/`: the settings of the paper. `manifests/`: the three files described under Data.

### Differences from the runs of the paper

- The models of the paper were trained on tiles built from the crown outlines of the field survey, which are not
  published. The published boxes, with the files in `manifests/`, give the same tiles, folds, boxes and masks, with
  one exception: the mask of ignored pixels of the MS-only model differs along the margin of the MS window in some
  tiles (about 0.01 % of the pixels in a sample of 156 tiles).
- At map level, 4 of the 820 ignore zones are slightly larger than in the paper (up to 0.28 m).
- Inference on another GPU changes the detection scores slightly. In a check of two published checkpoints (RGB and
  MS, fold F8, seed 0) on a laptop GPU, the AP of maps and tiles differed from the paper by at most 0.003 and the F1
  by at most 0.004; the thresholds chosen on the validation data moved by up to 0.012.
- Tree-FM: the published checkpoints hold the trained layers; with the backbone from its own repository the scores
  can differ in the last decimals. The Tree-FM maps of the paper were inferred in batches of 32 tiles, here of 16
  (the batch size of the run); every tile is predicted on its own, so this changes nothing but rounding.
- Training on a GPU is not deterministic: retrained models differ from the published ones, as runs with different
  seeds do. On a CPU (40 steps, same seed), training on the published data repeated the steps of the paper's code
  exactly for RGB. For RGB + MS, the mapping from RGB to MS pixels is computed in local metres instead of UTM
  coordinates and differs by rounding (below 1e-7 pixel), and for MS the mask above differs, so these runs drift
  apart after a few steps.
- The dataset has no geolocation, crown outlines, heights or species. The statistics of the paper that need them
  (crown diameter, height, distances between areas, the offset between the RGB and MS orthomosaics) cannot be
  recomputed from it.

## Crop case study

Crop and land-cover types (20 classes of `Crop_Label_lv2` in SwissCrop25) are mapped at 10 m in one region of
Switzerland (`CH_ROI.parquet`: 1,681 tiles of 128 × 128 px, 52.48 × 52.48 km) in 2021–2025. Each year is the test
year once (leave-one-year-out); the year before it validates (2022 for test year 2021) and the other three train.
Three seeds per fold (7777, 7778, 7779). Two experiments share the folds and the evaluation:

- **Crop-Task** (folder root): a TSViT trained from scratch on 24 Sentinel-2 dates per year (10 bands; experiment
  E10.2). The single-date baseline is a 2D U-Net on one acquisition (E10.1); its month (August) was chosen by the
  sweep E1.0b on validation year 2024.
- **Crop-FM** (`fm/`): a small ASPP head (0.39 M parameters) on the frozen AlphaEarth annual embeddings (64
  dimensions, Google Earth Engine `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`).

Models are compared on pixel-level macro F1 per test year, with a corrected t-test over the yearly scores
(Nadeau and Bengio, 2003), and on the class maps, with map accuracy estimated from a stratified sample.

### Data and models

| | Hugging Face repository | Revision used by the code | Size |
|---|---|---|---|
| SwissCrop25 (Lauber et al., CC BY 4.0) | [EOA-team/SwissCrop25](https://huggingface.co/datasets/EOA-team/SwissCrop25) | `5e68643e82ae` | 645 GB for the region (of 4.8 TB) |
| Crop-Task checkpoints (30: TSViT and U-Net) | [earthmapps/dl-workflow-cs2-crop-task](https://huggingface.co/earthmapps/dl-workflow-cs2-crop-task) | `90f7efcf6f2f` | 0.21 GB |
| Crop-FM checkpoints (15) | [earthmapps/dl-workflow-cs2-crop-fm](https://huggingface.co/earthmapps/dl-workflow-cs2-crop-fm) | `3cc5445de806` | 0.02 GB |

SwissCrop25 stores each year in shared shards: the region needs 19 Sentinel-2 shards per year, plus the labels,
temperature and metadata. Crop-FM does not need this download; it fetches the SwissCrop25 labels and metadata
itself, and the AlphaEarth embeddings from Earth Engine (a Google Cloud project registered for Earth Engine;
`earthengine authenticate` once). The embeddings are stored as int8, 1.76 GB per year. Neither the data nor the
embeddings are redistributed here.

The model cards name the folders of the authors' working copy: `case_study_2/` is `cs2_crop_timeseries/`, and
`case study 3/case study 3.2/` is `cs2_crop_timeseries/fm/`.

### Installation

Python 3.12. Install PyTorch for your CUDA version, then

```bash
pip install -r cs2_crop_timeseries/requirements.txt
```

Training needs Linux and a CUDA GPU: the SwissCrop25 training code in `SwissCrop25-main/` (thomaslauber/SwissCrop25,
MIT) starts its data workers with `fork` and its process group with NCCL. Prediction from the published
checkpoints also runs on a CPU.

### Reproducing the results

Run Crop-Task from `cs2_crop_timeseries/` and Crop-FM from `cs2_crop_timeseries/fm/`. Paths come from
`CS2_DATA_DIR` (the SwissCrop25 download, default `data/swisscrop25`), `CS2_ROI_DIR` (the region copy, default
`data/roi`) and `CS2_FM_DATA_DIR` (labels and embeddings of Crop-FM, default `fm/data`).

**1. Crop-Task data**

```bash
python scripts/download_data.py --out data/swisscrop25   # = CS2_DATA_DIR (its default); --list shows the 122 files
python scripts/prepare_data.py roi-copy                   # cuts the region out of the download into CS2_ROI_DIR
```

The tile index, the split, the normalisation statistics of every fold and the pixel counts of the paper are
included (`configs/data/`, `configs/splits/generated/`, `results/audit/`); `scripts/prepare_data.py` lists the steps
that rebuild them. `prepare_data.py label-counts inventory lv2` gives the share of each class in the labelled area
(class table of the supplement), and `prepare_data.py ndvi --partition test` the NDVI per class and 14 days of the
2025 test year (median and quartiles of winter and summer cereals: panel c of the figure on where the information
lies, drawn outside this code).

**2a. Crop-Task from the published checkpoints (no training)**

```bash
python scripts/fetch_checkpoints.py --model crop-task                    # results/E10.2_test_<year>/, E10.1_test_<year>/
python scripts/predict.py --run-dir results/E10.2_test_2025 --split test
python scripts/predict.py --run-dir results/E10.2_test_2025 --split test --incomplete   # 2025 only, see below
python scripts/make_map.py --run-dir results/E10.2_test_2025 --split test
```

`published_metrics.json` in each seed folder holds the paper's scores of that checkpoint. `make_map.py` draws the
map with the seed of the highest validation macro F1. The U-Net runs (`E10.1_test_<year>`) predict the same way, on
the month recorded with the run (August).

**2b. Crop-Task training**

```bash
python scripts/train.py --list configs/experiments/E10.2.yaml configs/experiments/E1.0b.yaml   # one command per run
python scripts/train.py configs/experiments/E10.2.yaml --seed 7777 --fold test_2021            # TSViT
python scripts/train.py configs/experiments/E1.0b.yaml --seed 7777 --month 8                   # month sweep (1 to 12)
python scripts/train.py configs/experiments/E10.1.yaml --seed 7777 --fold test_2021            # U-Net, after the sweep
python scripts/evaluate.py                    # validation scores
python scripts/evaluate.py --split test       # test scores, once every decision is made
```

The learning rate and weight decay (`configs/models/`) were tuned on validation year 2024 and are reused in every
fold. The tuning grids are `configs/experiments/E0.1.yaml` (U-Net) and `E0.2.yaml` (TSViT), one seed per grid point
(`train.py --list` gives the commands); the values in `configs/models/` were chosen from these grids (the runs of
the grids are not published). For the repetition with another validation year, set `fold` in `configs/base.yaml`
to another fold.

The preliminary experiments of the supplement use the single split of `configs/base.yaml` (train 2021–2023,
validation 2024, test 2025), each with three seeds except the month sweep E1.0b (one seed):

| Config | Model and input |
|---|---|
| `E1.0b`, `E1.1` | U-Net on the clearest acquisition of each month; on the month chosen on validation (August) |
| `E1.2` | U-Net on the 24 dates stacked as input channels |
| `E1.4`, `E1.11` | TSViT on the 24 dates, day of year raw; scaled as (day − 183) / 105.1 (the setting of E10.2) |
| `E1.7`, `E1.10` | TSViT without spatial attention; with the 24 dates stacked inside each token |
| `E1.8`, `E1.9` | TSViT on one date (August), with and without spatial attention |
| `E4.2` | TSViT in thermal time: dates chosen and encoded by growing degree days |
| `E8.1`, `E8.2`, `E8.3` | E4.2 with jittering, window warping, both |

Each augmented variant is compared with E4.2 on the validation year by a paired bootstrap over blocks of 4 × 4 tiles
(2,000 draws), after `predict.py --split val` and `evaluate.py` for both runs:

```bash
python scripts/paired_bootstrap.py --run-a results/E8.1 --run-b results/E4.2 --split val   # E8.2_ww, E8.3 likewise
```

**3. Crop-FM**

```bash
cd fm
python scripts/01_data_collection/select_tiles.py
python scripts/01_data_collection/extract_labels.py
python scripts/01_data_collection/collect_ae_embeddings.py --project <your Earth Engine project>
python scripts/03_training/train.py                            # or: python ../scripts/fetch_checkpoints.py --model crop-fm
python scripts/04_evaluation/evaluate.py --run-dir results/<run_id> --split val    # fetched checkpoints only
python scripts/04_evaluation/evaluate.py --run-dir results/<run_id> --split test
```

The split file (`fm/configs/splits/roi_loyo.json`) is included; it holds the same folds and tiles as Crop-Task.
The single-split runs of the supplement (dilation rates, augmentation, learning rate and weight decay) are
`train.py --fold test_2025` with `--set class_weighting=power` (the loss weighting of those runs, see
`configs/aspp.yaml`) and the setting compared, for example `--set "dilations=[1, 2, 4]" --tag d124`,
`--set augment=true --tag augment` or `--set learning_rate=0.01 --tag lr0.01`.

**4. Comparison, maps and map accuracy** (from `fm/`)

```bash
python scripts/04_evaluation/compare_cs2_experiments.py --src ../results --a E10.2 --b E10.1        # TSViT - U-Net
python scripts/04_evaluation/import_cs2_run.py --src ../results --experiment E10.2       # TSViT predictions, val and test
python scripts/04_evaluation/model_evaluation.py --run-a results/<tsvit run> --run-b results/<crop-fm run> \
    --name-a TSViT --name-b AEF                                                          # TSViT - Crop-FM
python scripts/05_figures/plot_model_scores.py --comparison results/comparisons/model_evaluation_<a>__vs__<b>
for run in results/<tsvit run> results/<crop-fm run>; do for year in 2021 2022 2023 2024 2025; do
    python scripts/04_evaluation/make_map.py --run-dir $run/test_$year --split test
    python scripts/04_evaluation/sample_map.py --map $run/test_$year/map_test_seed*.tif
    python scripts/04_evaluation/map_census.py --map $run/test_$year/map_test_seed*.tif
    python scripts/04_evaluation/estimate_map_accuracy.py --sample-dir $run/test_$year/map_validation
done; python scripts/04_evaluation/repeated_sampling.py --sample-dir $run/test_2025/map_validation; done
python scripts/05_figures/plot_map_scores.py --run-a results/<tsvit run> --run-b results/<crop-fm run>
python scripts/05_figures/table_map_classes.py --task results/<tsvit run>/test_2025/map_validation \
    --fm results/<crop-fm run>/test_2025/map_validation --out results/comparisons/table_map_classes_2025.tex
```

`compare_cs2_experiments.py` needs `predict.py --split test` of both experiments; for the published checkpoints it
takes their published test scores. `import_cs2_run.py` needs the TSViT predictions of every fold and seed for both
splits (`predict.py --split val` and `--split test`, and `--incomplete` for 2025). `model_evaluation.py` writes the
per-year scores, the pooled scores with bootstrap intervals and the corrected t-test. Each map uses the seed with the
best validation score of its fold, which `make_map.py` chooses (TSViT 7779, 7778, 7779, 7779, 7778 and Crop-FM 7779,
7778, 7778, 7779, 7779 for 2021 to 2025). `map_census.py` scores every labelled pixel, the value each estimate is
compared with; `repeated_sampling.py` repeats the sample of the 2025 maps 1,000 times.

### Differences from the runs of the paper

- `configs/base.yaml` of Crop-Task was not under version control and is rebuilt here. With it, the code
  rebuilds the run records of all 30 published Crop-Task runs exactly, except the hash of `base.yaml` itself.
- For this repository, paths were moved to environment variables and the scripts that predict, map and compare
  also accept the published checkpoints. The code hashes recorded in the included split files refer to the
  authors' versions of those files.
- Crop-Task's own evaluation leaves out 8 tiles of 2025 whose Sentinel-2 series ends on 27 July. The comparison
  with Crop-FM scores every tile, with these 8 predicted by `predict.py --incomplete`, so its TSViT scores for
  2025 differ slightly from those of `scripts/evaluate.py`.
- Training on a GPU is not deterministic: retrained models differ from the published ones, as runs with different
  seeds do.
- The map figure of the paper was laid out in QGIS from the GeoTIFF of `make_map.py`.

## License and citation

The code is released under the MIT License (see `LICENSE`). The dataset and the published checkpoints are released under CC BY 4.0
(see their pages on Hugging Face). The pretrained D-FINE weights are Apache-2.0; the DINOv3 weights are under the
DINOv3 License and are not redistributed. `cs2_crop_timeseries/SwissCrop25-main/` is a copy of part of the
SwissCrop25 code (MIT, its own `LICENSE`). SwissCrop25 (CC BY 4.0) and the AlphaEarth embeddings are not
redistributed.

If you use the code, the data or the models, please cite the paper:

TODO(citation of the paper)
