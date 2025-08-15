# Cross-Modal Masked Modeling: MAE + DINOv2 + Latent Diffusion

This repository implements a PhD-level project for cross-modal masked modeling, combining MAE-style pretraining with DINOv2 for robust representations and latent diffusion for conditional generation (e.g., text-to-image). It extends MAETok to multimodal settings.

## Setup
1. Clone the repo: `git clone https://github.com/yourusername/cross-modal-mae-diffusion.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Download datasets: Run `python data/prepare_coco.py` (uses Hugging Face to download MS-COCO).

## Usage
- Pretrain MAETok: `python pretrain_maetok.py`
- Train Diffusion: `python train_diffusion.py`
- Sample: `python sample.py --prompt "A red apple on a table"`
- Evaluate: `python evaluate.py`

## Notebooks
- `notebooks/pretraining.ipynb`: Step-by-step pretraining.
- `notebooks/generation.ipynb`: Visualization of samples.
- `notebooks/downstream_transfer.ipynb`: Transfer learning evaluation.

## Citations
- MAE: He et al., 2021
- DINOv2: Oquab et al., 2023
- MAETok: Recent works on continuous tokenizers
- Latent Diffusion: Rombach et al., 2022
