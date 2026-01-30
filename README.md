# MECS1033 Assignment 4: Deep Learning

This repository contains a training script, `pneumonia_detector.py`, that trains a pneumonia classifier from chest X-ray images using transfer learning (MobileNetV2).

## Prerequisites

- Python 3.9+ (recommended)

## Setup (Windows / PowerShell)

From the directory root:

1) Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Download Dataset

1) Download pneumonia dataset from `https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia`

2) Extract and place dataset to `\chest_xray` in the root folder of this project.

3) Structure of directory after extracting dataset should be like this:
```
chest_xray
	L test
		L NORMAL
	 	L PNEUMONIA
	L train
		L NORMAL
		L PNEUMONIA
	L val
		L NORMAL
		L PNEUMONIA

pneumonia_detector.py
```

## Run training

```powershell
python .\pneumonia_detector.py
```

## Outputs

After training, the script saves the following files in the `\outputs` directory:

- `best_model.keras`
- `final_model.keras`
- `training_curves_loss.png`
- `training_curves_acc.png`
- `confusion_matrix.png`
- `test_metrics.json`
