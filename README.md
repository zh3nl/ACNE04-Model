# ACNE04-Model

A deep learning project for acne lesion **detection** (Task 1) and cross-domain **classification** (Task 2). Both tasks are implemented as self-contained Jupyter notebooks that run top-to-bottom.

- **Task 1 — `task1.ipynb`**: Train and compare two object detectors (YOLOv5 and RT-DETR) on the ACNE04 dataset.
- **Task 2 — `task2.ipynb`**: Train a binary acne classifier on ACNE04 patches and evaluate cross-domain generalization to the DermNet dataset, with histogram matching, aggressive augmentation, and Grad-CAM interpretability.

---

## Models used

### Task 1 — detection

| Model | Checkpoint | What it is |
|---|---|---|
| **YOLOv5s** | `yolov5su.pt` | A small, single-stage CNN object detector from Ultralytics. "You Only Look Once" predicts bounding boxes and class scores in one forward pass across a grid of image regions, which makes it fast and a strong real-time baseline. The `s` variant is the small-capacity version (~7 M parameters); the `u` suffix denotes Ultralytics' anchor-free re-implementation. Pretrained on the COCO dataset (80 classes) and fine-tuned here on ACNE04. |
| **RT-DETR-R50** | `PekingU/rtdetr_r50vd` (HuggingFace) | A **Real-Time Detection Transformer**: a transformer-based detector that replaces the anchor/NMS post-processing of YOLO-family models with a set-prediction head, while using an efficient hybrid encoder to stay real-time. `R50` = ResNet-50 backbone; `vd` = the "variant-D" ResNet with improved downsampling. Pretrained on COCO and fine-tuned here on ACNE04 in COCO format. |

### Task 2 — classification

| Model | Checkpoint | What it is |
|---|---|---|
| **ResNet-18 (baseline)** | `torchvision` ImageNet-pretrained | A 18-layer **Residual Network**, the classic CNN that introduced "skip connections" so that gradients can bypass layers during training. It's small (~11 M parameters), fast, and a standard transfer-learning baseline for image classification. The final fully-connected layer is replaced with a 2-class head for acne vs. non-acne. Saved to `runs/task2_checkpoints/baseline_resnet18.pt`. |
| **ResNet-18 (domain-adapted)** | Same architecture, retrained | Identical architecture to the baseline, but retrained with aggressive augmentation (perspective, blur, stronger color jitter, random erasing, etc.) and evaluated with histogram matching and test-time augmentation so it generalises better from ACNE04 to DermNet. Saved to `runs/task2_checkpoints/adapted_resnet18.pt`. |
| **Grad-CAM** | Not a separate model | An interpretability technique, not a model. It runs on the already-trained adapted ResNet-18 and produces heatmaps over the input image by weighting the activations of the last convolutional block (`layer4[-1]`) by the gradients flowing into them — showing *where* the network is looking when it predicts "acne". |

---

## 1. Requirements

### Hardware
- **GPU** strongly recommended. 
- CPU-only execution is possible but impractical for Task 1.
- ~20 GB free disk space (datasets + model checkpoints).

### Software
- **OS**: Windows 10/11, Linux, or macOS. 
- **Python**: 3.10 or newer.
- **CUDA**: 13.0 (matching the `cu130` PyTorch wheels the notebooks install). If you have a different CUDA version, edit the first install cell in each notebook to point at the matching PyTorch wheel index (see https://pytorch.org/get-started/locally/).
- **Jupyter**: JupyterLab, VS Code, or classic Jupyter Notebook.

### Accounts & API keys
You will need free accounts on the following services before running the notebooks:

| Service | Used by | What to grab |
|---|---|---|
| [Roboflow](https://app.roboflow.com/) | Task 1 | Your personal API key from https://app.roboflow.com/settings/api |
| [Kaggle](https://www.kaggle.com/) | Task 2 | `kaggle.json` API token (Account → Create New Token) |

---

## 2. One-time setup

### Step 1 — Clone the repository and enter it
```bash
git clone <this-repo-url> ACNE04-Model
cd ACNE04-Model
```

### Step 2 — Create and activate a virtual environment
```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### Step 3 — Create the `.env` file for the Roboflow key (Task 1)
Create a plain text file named `.env` in the project root with this single line:
```
ROBOFLOW_API_KEY=your_key_here
```
The notebooks load this automatically via `python-dotenv`.

### Step 4 — Configure Kaggle credentials (Task 2)
Download `kaggle.json` from your Kaggle account page, then place it at:
- **Windows**: `C:\Users\<you>\.kaggle\kaggle.json`
- **macOS / Linux**: `~/.kaggle/kaggle.json` (then `chmod 600 ~/.kaggle/kaggle.json`)

### Step 5 — Install Jupyter and open the notebooks
```bash
pip install jupyterlab
jupyter lab
```
All other Python dependencies (PyTorch, ultralytics, transformers, kagglehub, etc.) are installed by the first cell of each notebook — you do **not** need to install them manually.

---

## 3. Task 1 — YOLOv5 vs. RT-DETR detection

**Notebook:** `task1.ipynb`
**Expected runtime on a single GPU:** ~3.5 hours end-to-end.

### What it does, step by step
1. **Install dependencies** — PyTorch (CUDA 13.0), `ultralytics`, `roboflow`, `transformers`, `accelerate`, `supervision`, `albumentations`, `torchmetrics`, etc.
2. **Download the ACNE04 dataset** from Roboflow in both formats:
   - YOLOv5 format → `datasets/acne04-yolo/` (with `data.yaml`)
   - COCO format → `datasets/acne04-coco/`
   - 5 classes: *Acne, nodules and cysts, papules, pustules, whitehead and blackhead*.
   - Split: 2,973 train / 283 val / 142 test images.
3. **Exploratory data analysis** — integrity checks, per-class bar charts, bounding-box size distributions, and a spatial heatmap of annotation centers.
4. **Train YOLOv5s** (`yolov5su.pt`): 50 epochs, 640×640, batch 16, early-stopping patience 10.
5. **Evaluate YOLOv5** on the test set — mAP@0.5, mAP@0.5:0.95, per-class precision/recall, plus training curves and sample predictions.
6. **Train RT-DETR** (`PekingU/rtdetr_r50vd` from HuggingFace): 4 epochs, batch 8, LR 5e-5, 100 warmup steps, FP16 mixed precision.
7. **Evaluate RT-DETR** — same metrics plus a confusion matrix.
8. **Compare the two models** — summary table, side-by-side bar chart, and a gallery of Ground-Truth / YOLOv5 / RT-DETR detections on the same test images.

### How to reproduce
1. Open `task1.ipynb`.
2. **Run → Run All Cells.** No manual intervention is needed — Roboflow downloads the dataset automatically using your `.env` key.
3. Wait for training to complete (progress bars appear under each `trainer.train()` or `model.train()` call).

### Outputs you should see when it's done
- `runs/yolov5/acne04/weights/best.pt` — best YOLOv5 checkpoint.
- `runs/yolov5/acne04/results.csv` and `results.png` — training metrics and curves.
- `runs/yolov5/acne04_test/` — test-set evaluation images.
- `runs/rtdetr/acne04/checkpoint-1488/` — final RT-DETR checkpoint (`model.safetensors`, ~164 MB).
- A comparison table and gallery displayed in the notebook.

---

## 4. Task 2 — Cross-domain classification (ACNE04 → DermNet)

**Notebook:** `task2.ipynb`
**Expected runtime on a single GPU:** ~25–40 minutes.
**Prerequisite:** Task 1 must have been run first (it creates `datasets/acne04-coco/`, which Task 2 reuses).

### What it does, step by step
1. **Install dependencies** — PyTorch (CUDA 13.0), `grad-cam`, `kagglehub`, `scikit-learn`, `matplotlib`, `seaborn`.
2. **Build the ACNE04 patch dataset**:
   - Crop 224×224 **positive** patches from every bounding box (with 20% padding, `PAD_FACTOR=1.2`).
   - Mine **negative** patches from clear-skin regions (IoU < 0.05 with any box), keeping a 1.5:1 negative:positive ratio.
3. **Train the baseline ResNet-18** on those patches:
   - ImageNet-pretrained weights, 15 epochs, batch 64, Adam LR 0.01, StepLR (size 8, γ 0.3), patience 6.
   - Mild augmentation: horizontal flip, ±15° rotation, light color jitter.
   - Saved to `runs/task2_checkpoints/baseline_resnet18.pt`.
4. **Download DermNet** from Kaggle (`shubhamgoel27/dermnet`) via `kagglehub`. Labels are binarised: *acne* and *rosacea* → 1, everything else → 0. Cached under `~/.cache/kagglehub/`.
5. **Evaluate the baseline on DermNet** (unseen domain) to measure the domain gap.
6. **Train a domain-adapted ResNet-18** with:
   - Aggressive augmentation (perspective, vertical flip, random resized crop, stronger color jitter, Gaussian blur, random erasing, grayscale).
   - `WeightedRandomSampler` for balanced batches.
   - Saved to `runs/task2_checkpoints/adapted_resnet18.pt`.
7. **Four-configuration evaluation on DermNet test**:
   - **A**: baseline, no adaptation
   - **B**: baseline + histogram matching
   - **C**: adapted model, no TTA
   - **D**: adapted model + histogram matching + test-time augmentation
   - Reports accuracy, F1, AUROC, confusion matrices, and ROC curves.
8. **Grad-CAM interpretability** — overlays the adapted model's attention (on `layer4[-1]`) for 12 hand-picked DermNet samples spanning true/false positives and negatives.

### How to reproduce
1. Make sure Task 1 has already been run once (so `datasets/acne04-coco/` exists).
2. Open `task2.ipynb`.
3. **Run → Run All Cells.** The first run downloads DermNet (a few GB); subsequent runs use the cache.

### Outputs you should see when it's done
- `runs/task2_checkpoints/baseline_resnet18.pt`
- `runs/task2_checkpoints/adapted_resnet18.pt`
- In-notebook: patch gallery, domain-gap comparison, histogram-matching before/after, training curves, a 4-configuration metrics table and bar chart, confusion matrices, ROC curve, and Grad-CAM overlays.

---

## 5. Reproducibility notes

- Both notebooks set `SEED = 42` where relevant, but some GPU kernels are non-deterministic — expect small (<1%) metric variation between runs.
- Data-loader `num_workers=0` is used for Windows stability; on Linux you can raise this to speed up training.
- Dataset paths in the notebooks are **relative** (`./datasets/...`, `runs/...`), so the project is portable as long as you launch Jupyter from the repo root.
- The first install cell pins PyTorch to `cu130`. If `torch.cuda.is_available()` returns `False` after install, your CUDA driver does not match — change that one URL to the wheel index for your CUDA version and re-run the cell.

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| Roboflow download fails with 401/403 | Re-check `.env` has `ROBOFLOW_API_KEY=<key>` and that you restarted the Jupyter kernel. |
| `kagglehub` error "Could not find kaggle.json" | Place `kaggle.json` at `~/.kaggle/kaggle.json` (Linux/Mac) or `%USERPROFILE%\.kaggle\kaggle.json` (Windows). |
| `torch.cuda.is_available()` returns `False` | CUDA/driver mismatch. Edit the PyTorch install line in the first cell to the correct wheel index and re-run. |
| Out-of-memory during RT-DETR training | Lower `per_device_train_batch_size` from 8 to 4 in the RT-DETR `TrainingArguments` cell. |
| Task 2 can't find `datasets/acne04-coco/` | Run Task 1 first — Task 2 reuses the Roboflow-downloaded dataset from Task 1. |

---

## 7. Project layout

```
ACNE04-Model/
├── task1.ipynb                  # Detection: YOLOv5 + RT-DETR
├── task2.ipynb                  # Classification + domain adaptation
├── .env                         # You create this — holds ROBOFLOW_API_KEY
├── datasets/
│   ├── acne04-yolo/             # Created by task1 (YOLO format)
│   └── acne04-coco/             # Created by task1, reused by task2
├── runs/
│   ├── yolov5/acne04/           # YOLOv5 training artifacts
│   ├── rtdetr/acne04/           # RT-DETR training artifacts
│   └── task2_checkpoints/       # ResNet-18 baseline + adapted weights
├── yolov5su.pt                  # Pretrained YOLOv5s weights (auto-downloaded)
└── README.md
```
