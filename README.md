# GraphDRA-Net

2D segmentation of kidney, tumor and cyst from CT slices, using a hybrid CNN, Transformer and graph attention network.

## Method

- **Encoder:** VGG16 and Swin-Base (224×224), both ImageNet-pretrained, with progressive feature fusion
- **Graph module:** graph attention networks (DGL) on k-NN graphs at two resolutions (7×7, k=8 and 14×14, k=12)
- **Decoder:** multi-scale decoder with dilated convolutions and global pooling
- **Loss:** class-weighted soft Dice plus class-weighted cross-entropy

## Installation

```bash
pip install -r requirements.txt
```

A CUDA GPU is recommended. Install the `torch` and `dgl` builds that match your CUDA version. The pretrained weights are downloaded on first run.

## Data preparation

The script reads 224×224 image slices and PNG masks. Mask values:

| Value | Class |
|---|---|
| 0 | Background |
| 1 | Kidney |
| 2 | Tumor |
| 3 | Cyst |

For an image named `X_image.jpg`, the mask is `X_mask.png`. Otherwise it is `X_mask.png` or `X.png`. Filenames should contain a case number (for example `case_00012`), so that all slices of one case stay in the same fold.

Expected layout for `K21`:

```
BASE/
└── K21_Main_Data/
    ├── train_224_k21/
    │   ├── train_images_224_k21/
    │   └── train_masks_224_k21/
    └── val_224_k21/
        ├── val_images_224_k21/
        └── val_masks_224_k21/
```

Expected layout for `K23`:

```
BASE/
└── K23_GREY_25/
    ├── train_set_224/
    │   ├── train_images/
    │   └── train_masks/
    └── val_set_224/
        ├── val_images/
        └── val_masks/
```

The train and validation folders are pooled, then split again by cross-validation. The data is not included in this repository.

## Usage

Set `BASE` (your data folder) and `DATASET` (`'K21'` or `'K23'`) at the top of `graphdra_net.py`, then run:

```bash
python graphdra_net.py
```

## Training settings

| Setting | Value |
|---|---|
| Cross-validation | 6-fold, case-level, stratified by classes present |
| Epochs | 30 (3 warm-up, then cosine decay) |
| Batch size | 16, with 2 gradient accumulation steps |
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-5 |
| Seed | 42 |

## Outputs

Results are saved in `results_<DATASET>/`:

- `history_fold<k>.json`: loss and pixel accuracy per epoch
- `curves_<DATASET>.png`: training and validation curves

Dice, IoU, HD95 and ASD are printed to the console for each fold and as mean ± SD. They are computed per slice. A class absent from both prediction and ground truth scores Dice and IoU of 1. HD95 and ASD are in pixels, and infinite values are excluded from the mean.
