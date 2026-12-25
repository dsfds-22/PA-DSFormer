# PA-DSFormer

**PA-DSFormer: Perspective-Adaptive Directional Sampling for Emergency Lane Outer Boundary Detection**

This repository contains the V1.0 research code for the manuscript, including two model architectures:

- **A0 / B0-00** — the task-specific SegFormer-B1 baseline with a single boundary-band head.
- **A4 / E3-Z1** — PA-DSFormer, which adds a unit-spacing X branch, a row-increasing-spacing Y branch, and a 3×3 Z convolution branch, fused in Z, X, Y order.

Given an 800 × 450 RGB road image, the model predicts one binary boundary band. The repository contains source code and configurations only.

## Environment installation

Use CPython 3.10–3.12. The archived training runs used Python 3.12.4, PyTorch 2.9.1 with CUDA 12.9, and an NVIDIA A10G GPU. Local validation used Python 3.10.20 with PyTorch 2.9.1 and CUDA 12.8.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements.txt
```

The inference and evaluation scripts accept `--device cpu`; otherwise CUDA is selected when available. Training requires CUDA. See the [PyTorch installation guide](https://pytorch.org/get-started/locally/) for other platforms and drivers.

## Dataset download and use

Download **ELOBFormer v1.0** from [Harvard Dataverse](https://doi.org/10.7910/DVN/GIPO6A) and set `DATA` to the directory containing the public LabelMe files and protocol CSV files:

```text
$DATA/
├── development_labelme/
│   ├── train_val/<sample_id>.jpg and <sample_id>.json
│   └── test/<sample_id>.jpg and <sample_id>.json
├── final_test_labelme/<prefix>/<sample_id>.jpg and <sample_id>.json
└── protocols/
    ├── development/splits/{train,val,test}.csv
    └── final_test/splits/test.csv
```

```bash
DATA=/path/to/emergency_outer_boundary_dataset_v1
```

The loader reads the original public CSV manifests in their published order. Training sample `041_000339` was excluded before formal training because the local image file was corrupted and could not be opened. No separate sample-ID list is stored in this repository.

The resulting populations are Train 3,001 (2,375 positive / 626 negative), Val 524 (343 / 181), Test-dev 601 (541 / 60), and Final-Test 300 (208 / 92).

LabelMe boundary `linestrip` annotations (`right_boundary` or `emergency_outer_boundary`) are rasterized in memory using a line thickness of 12 pixels. No generated masks are stored. Images are converted to RGB, scaled to `[0, 1]`, and normalized with mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. Only the training split applies brightness, contrast, and color augmentation.

Final-Test is reserved for independent evaluation and is not used for training, checkpoint selection, or threshold tuning.

## Model weights

The trained model weights are not included in this repository. Their public release is pending verification of checkpoint provenance and redistribution permissions.

Once available, download the weights from **GitHub Releases** and place them outside the repository:

```bash
ASSETS=/path/to/weights
A0="$ASSETS/segformer_b1_seed42.pth"
A4="$ASSETS/pa_dsformer_seed42.pth"
```

The currently archived checkpoints are listed below.

| Model | Experiment | Seed | Best epoch | File | SHA-256 |
|---|---|---:|---:|---|---|
| A0 | B0-00 | 42 | 19 | `segformer_b1_seed42.pth` | `e418ce6830323421e38a27e800a3f77da2c6c6abc16da31966fe6e92c4a85bca` |
| A4 | E3-Z1 | 42 | 31 | `pa_dsformer_seed42.pth` | `d9b44d27e9c19e400c046adb25539a40cb4165a691022bd59a8c2e98e1e50c68` |

Both files are bare PyTorch `state_dict` files containing model tensors only, with no optimizer, scheduler, AMP, RNG, or training state. The correspondence between these archived checkpoints and the reported manuscript results remains to be verified.

## Training

Training starts from the external generic MiT-B1 initialization, which is not bundled. Download it from OpenMMLab; the script enforces its SHA-256:

```bash
MIT=mit_b1_20220624-02e5a6a1.pth
curl -fL "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/$MIT" -o "$MIT"
sha256sum "$MIT"
# Expected: 02e5a6a1449504a39e2f13d9638e28004904a86cd1db793eece0de41f9e053e6
```

From the repository root, with `$DATA` and `$MIT` set:

```bash
python train.py --model A0 --data "$DATA" --pretrained "$MIT" --out runs/A0
python train.py --model A4 --data "$DATA" --pretrained "$MIT" --out runs/A4
```

The supplied configuration uses AdamW (learning rate `1e-4`, weight decay `0.01`), batch size 8, 80 epochs, five epochs of linear warmup from `1e-5` to `1e-4`, followed by polynomial decay to `1e-6` with power 1, AMP, BCE + Dice loss, and square-root scene-weighted sampling with replacement.

The random seed is set to 42. Early stopping is disabled, and the highest validation IoU selects `best.pth`. The output directory contains `metrics.csv`, `best.pth`, and `last.pth`. Each `--out` must be a new directory.

## Inference

With an available A4 checkpoint, run single-image inference:

```bash
python infer.py --model A4 --weights "$A4" \
  --input "$DATA/development_labelme/test/027_0019_rgb.jpg" \
  --out predictions/single_A4
```

For a flat folder of images with unique filename stems:

```bash
python infer.py --model A4 --weights "$A4" \
  --input /path/to/images \
  --out predictions/folder_A4
```

For A0, use `--model A0` and `--weights "$A0"`.

Inputs must be 800 × 450. Each input produces a same-size grayscale PNG containing 0 and 255. The probability threshold is 0.5, with no post-processing. Add `--device cpu` to run without CUDA. Each `--out` must be a new directory.

## Evaluation

Use a frozen checkpoint and a new output directory for each run.

```bash
python evaluate.py --model A0 --weights "$A0" --data "$DATA" --split val --out results/A0-val
python evaluate.py --model A4 --weights "$A4" --data "$DATA" --split val --out results/A4-val

python evaluate.py --model A0 --weights "$A0" --data "$DATA" --split test_dev --out results/A0-test_dev
python evaluate.py --model A4 --weights "$A4" --data "$DATA" --split test_dev --out results/A4-test_dev

python evaluate.py --model A0 --weights "$A0" --data "$DATA" --split final_test --out results/A0-final_test
python evaluate.py --model A4 --weights "$A4" --data "$DATA" --split final_test --out results/A4-final_test
```

Evaluation runs in FP32 with batch size 4, an inclusive probability threshold of 0.5, a 5-pixel boundary tolerance, and no post-processing. It writes `summary.csv` and `per_image.csv`.

The nine reported metrics are `IoU`, `Dice`, `PosBF1`, `PMBE`, `CMBE`, `Coverage`, `Continuity`, `PosEmpty`, and `NegFP`.

`IoU` and `Dice` average over all images. `PosBF1`, `PMBE`, `Coverage`, and `Continuity` average over positive images. `CMBE` is conditional on non-empty predictions on positive images. `PosEmpty` counts missed positive images, and `NegFP` counts negative images with a non-empty prediction.

## Citations

If you use this work, please cite:

- **PA-DSFormer:** *PA-DSFormer: Perspective-Adaptive Directional Sampling for Emergency Lane Outer Boundary Detection* (manuscript).
- **Dataset:** Yuchen Ai, Ao Zhou, and Yuhang Zhang (2026). *ELOBFormer: An Emergency-Lane Outer Boundary Dataset for Complex Highway Scenes (Version 1.0)*. Harvard Dataverse. [doi:10.7910/DVN/GIPO6A](https://doi.org/10.7910/DVN/GIPO6A).
- **SegFormer:** Enze Xie et al., *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*, NeurIPS 2021. [NVlabs/SegFormer](https://github.com/NVlabs/SegFormer).
- **Dynamic Snake Convolution:** Yaolei Qi et al., *Dynamic Snake Convolution Based on Topological Geometric Constraints for Tubular Structure Segmentation*, ICCV 2023. [YaoleiQi/DSCNet](https://github.com/YaoleiQi/DSCNet).
- **Initialization:** [OpenMMLab MMSegmentation](https://github.com/open-mmlab/mmsegmentation) and its external MiT-B1 checkpoint.

## License

This repository contains components governed by different licenses.

- Original project-specific contributions that are not subject to third-party license restrictions are licensed under the MIT License.
- Reused boundary-project and DSCNet-derived portions retain their respective MIT licenses.
- Covered SegFormer materials and derivative works remain subject to the NVIDIA Source Code License, including its non-commercial research or evaluation use restriction.

See [LICENSE](LICENSE), [THIRD_PARTY.md](THIRD_PARTY.md), and the complete third-party license notices in [licenses/](licenses/).

The generic MiT-B1 checkpoint and the dataset are separate external resources under their own terms. This code release grants no additional rights to model weights or datasets.