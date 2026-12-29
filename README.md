# Not All Scales Receive the Same Attention

PyTorch code for **StageSeg**, from the paper **"Not All Scales Receive the Same Attention: Stage-Aware Refinement with Frozen Sobel Boundary Priors for Polyp Segmentation"**. The paper is in the final stage of review at Computer Modeling in Engineering & Sciences (CMES).

The model refines each PVTv2-B2 encoder stage with the operator suited to it:

- **OSA** (spatial attention from mean, max, median, and variance) at the shallow stage
- **GFR** (pooling-free gate) at the deeper stages
- **BFE** (frozen per-channel Sobel prior) at stride 16 and on a contour-supervised stride-4 edge branch
- **SCA** (1×7 / 7×1 strip convolutions) at the deepest stage
- **PF** units that return the pre-attention features to the streams
- a context-guided decoder (**CGD**)

Every refinement module starts as an identity mapping (LayerScale, γ = 1e-3).

| | Value |
|---|---|
| Parameters | 25.78 M |
| MACs (352×352) | 11.67 G |
| Speed (RTX 4090, batch 1, FP32) | 82 FPS forward pass, 43 FPS end to end |
| mDice, five-dataset average (3 seeds) | 0.866 ± 0.004 |

## 1. Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.8, PyTorch 2.1.1, CUDA 12.1.

**Encoder weights.** Download `pvt_v2_b2.pth` (ImageNet-1k) from the [official PVT release](https://github.com/whai362/PVT/releases/tag/v2) and place it in `./pretrained_pth/`. It is also needed for testing, because the model is built before the checkpoint is loaded.

**Data.** Use the standard PraNet training and test sets ([PraNet repository](https://github.com/DengPingFan/PraNet)):

```
data/
  TrainDataset/{images,masks}                    # 900 Kvasir-SEG + 550 CVC-ClinicDB
  TestDataset/{CVC-300,CVC-ClinicDB,Kvasir,CVC-ColonDB,ETIS-LaribPolypDB}/{images,masks}
```

Use `data/` or set `POLYP_DATA=/path/to/data`.

## 2. Data split and model selection

The 1,450 training images are split, stratified by source and with seed 42, into **1,305 training** and **145 validation** images. The checkpoint with the highest validation Dice is used. The test sets are read only once, by the selected checkpoint.

The split is created automatically by `utils/split.py` and written to each run folder. The exact image-level lists are in `splits/split_lists.txt` and `splits/split_manifest.json`. The same split is used for every model, including the retrained competitors.

## 3. Training

The defaults of `Train.py` give the model used in the paper: AdamW, lr 1e-4 (backbone ×0.1), 5-epoch warm-up, cosine decay to 1e-6, 100 epochs, batch 16, multi-scale {0.75, 1, 1.25}, AMP, EMA 0.999.

```bash
python Train.py --gpu 0 --seed 1        # about 1 h on one RTX 4090
```

All three seeds, or the whole ablation table, can be run from a job file. Each GPU runs its jobs one after another in its own tmux window:

```bash
GPUS=0,1,2 ./tmux_run.sh scripts/final.txt
GPUS=0,1,2 ./tmux_run.sh scripts/ablations.txt
python aggregate.py --criterion best_val      # mean ± sd over seeds, per tag
```

## 4. Testing

```bash
python Test.py --run runs/<run_id> --ckpt best_val --gpu 0 --save_maps
```

This writes `per_image.csv` (Dice, IoU, weighted F, S-measure, mean E-measure, MAE, HD95, Boundary IoU) and `summary.json` into `runs/<run_id>/test_best_val/`.

Protocol: the map is resized to the ground-truth size, passed through a sigmoid, and min-max normalised. Dice and IoU are computed on the continuous map, HD95 and Boundary IoU on the map binarised at 0.5.

**Trained weights.** The three seeds of the final model are attached to the GitHub release as `final_s1.zip`, `final_s2.zip`, and `final_s3.zip`. Each contains `config.json` and `best_val.pth`. Unzip one into `runs/` and run `Test.py` on it:

```bash
unzip final_s1.zip -d runs/ && python Test.py --run runs/final_s1 --save_maps
```

## 5. Retrained competitors (controlled comparison)

Polyp-PVT, CTNet, and ASGNet are retrained from their official code. Their architecture, loss, augmentation, optimiser, schedule, and epochs are kept unchanged. Only three things follow our protocol: the training data (our 1,305 images), checkpoint selection (our 145 validation images), and, for ASGNet, the batch layout (2 × 20 accumulated batches instead of 40 images on 4 GPUs).

```bash
cd competitors
git clone https://github.com/DengPingFan/Polyp-PVT.git      # commit cd71fbf
git clone https://github.com/Fhujinwu/CTNet.git             # commit a29b2be
git clone https://github.com/CSYSI/ASGNet.git               # commit 97c4e74
python prep_competitors.py        # split folders, ASGNet edge labels, MiT-B3 key renaming
python fair_train.py --method polyppvt --gpu 0 --seed 1   # also: ctnet, asgnet
```

The weights each repository expects go in `competitors/pretrained_pth/`: `pvt_v2_b3.pth` for ASGNet and `mit_b3.pth` for CTNet (created by `prep_competitors.py` from the HuggingFace `nvidia/mit-b3` checkpoint). Prediction maps are written to `competitors/maps/<method>_s<seed>/` and scored with `eval_maps.py`.

## 6. Analyses in the paper

| Script | Output |
|---|---|
| `run_fair_stats.sh`, `analysis.py` | Per-dataset Wilcoxon tests, Holm correction, paired bootstrap CIs |
| `failure_analysis.py` | Boundary F-score, false positives, subgroups (specular highlights, low contrast, size) |
| `size_significance.py` | Dice by lesion size |
| `robustness.py` | Rotation (0–90°) and input-size (256–480) robustness |
| `bench_all.py` | Parameters, MACs, latency, FPS, and peak memory for all four models |
| `check_leakage.py` | Near-duplicate check between training and test images |
| `make_paper_figures.py`, `make_fig1_features.py` | Figures |

## Citation

The citation will be added after publication.

## Acknowledgements

The PVTv2 encoder code is adapted from [PVT](https://github.com/whai362/PVT). The evaluation protocol follows [PraNet](https://github.com/DengPingFan/PraNet) and [Polyp-PVT](https://github.com/DengPingFan/Polyp-PVT).
