# MECS1033_Deep_Learning
MECS1033 Advanced Artificial Intelligence: Assignment 4 - Deep Learning

This repository contains a training script, `pneumonia_detector.py`, that trains a pneumonia classifier from chest X-ray images using transfer learning (MobileNetV2).

## Prerequisites

- Python 3.9+ (recommended)
- A dataset folder with the structure shown below

## Setup (Windows / PowerShell)

From the repository root:

1) Create and activate a virtual environment (optional but recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset layout

The script expects this directory structure:

```
<DATA_DIR>/
	train/
		NORMAL/
		PNEUMONIA/
	val/
		NORMAL/
		PNEUMONIA/
	test/
		NORMAL/
		PNEUMONIA/
```

Images should be `.png`, `.jpg`, or `.jpeg`.

## Download dataset (KaggleHub)

This project works well with the Kaggle dataset: `paultimothymooney/chest-xray-pneumonia`.

1) Create a Kaggle API token

- Go to Kaggle → Account → “Create New Token” (downloads `kaggle.json`).
- Place it at:
	- Windows: `%USERPROFILE%\.kaggle\kaggle.json`

2) Download with KaggleHub

```powershell
python -c "import kagglehub; p=kagglehub.dataset_download('paultimothymooney/chest-xray-pneumonia'); print(p)"
```

KaggleHub will print a local cache path. Inside that folder, the dataset typically contains a `chest_xray/` directory with `train/`, `val/`, and `test/`.

When running training, set `--data_dir` to that `chest_xray` folder (not the parent cache folder).

## Run training

Basic run (writes outputs to `outputs/`):

```powershell
python pneumonia_detector.py --data_dir .\data
```

Custom output folder and training schedule:

```powershell
python pneumonia_detector.py --data_dir .\data --out_dir .\outputs --epochs_head 5 --epochs_finetune 5
```

### Common arguments

- `--data_dir` (required): folder containing `train/`, `val/`, `test/`
- `--out_dir`: where models/plots/metrics are saved (default: `outputs`)
- `--img_size`: input image size (default: 224)
- `--batch_size`: batch size (default: 32)
- `--epochs_head`: epochs with base frozen (default: 5)
- `--epochs_finetune`: fine-tuning epochs (default: 5)
- `--finetune_layers`: unfreeze last N layers (default: 30)
- `--seed`: random seed (default: 42)

## Outputs

After training, the script saves (in `--out_dir`):

- `best_model.keras` (best by validation AUC)
- `final_model.keras` (final trained model)
- `training_curves_loss.png` and `training_curves_acc.png`
- `confusion_matrix.png`
- `test_metrics.json`
