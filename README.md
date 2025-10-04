# Vision Transformer (ViT) on CIFAR-10 — Q1

## Overview

This repository contains a short, easy-to-understand implementation of a Vision Transformer (ViT) trained on CIFAR-10 using plain PyTorch. The code is intentionally simple and written in a human-friendly style so you can explain every line during evaluation. The notebook implements patching, positional embeddings, a CLS token, a small Transformer encoder stack, and a classification head.

---

## How to run (Google Colab — recommended)

1. Open Google Colab: [https://colab.research.google.com](https://c# Vision Transformer (ViT) on CIFAR-10 — Complete Submission README

> **Repo contents (must be exactly these three files):**
> `question1.ipynb` - ViT implementation & training (Colab-ready)
> `question2.ipynb` - Q2 placeholder (or Q2 solution if you add it)
> `README.md` - This file

---

# 1. Overview

This repository contains a short, easy-to-understand implementation of a Vision Transformer (ViT) for CIFAR-10 (Question 1) and a minimal placeholder for Question 2. The code and notebooks are written in plain, human-style Python with comments so you can explain every line during evaluation. The notebooks are intended to run on **Google Colab (GPU)** that environment avoids common Windows binary/DLL problems.

---

# 2. Files & purpose

* **`question1.ipynb`**

  * Clean, readable ViT implementation in PyTorch.
  * Includes: data loading (CIFAR-10), simple augmentations, patching, CLS token, positional embeddings, small Transformer encoder stack, training loop, validation, and test evaluation.
  * Saves best checkpoint and a small results file in the notebook runtime (display location will be printed in the notebook).
  * Every cell contains comments describing what it does.

* **`question2.ipynb`**

  * Placeholder notebook. If you have Q2 instructions, replace this with the real solution. Contains:

    * Title + short description,
    * environment info cell (Python / torch / torchvision versions),
    * a tiny demo cell (prints “Hello Q2” or shows a couple of CIFAR images),
    * final note to grader.

* **`README.md`**

  * This file — combined instructions, details, troubleshooting, and submission checklist.

---

# 3. How to run (Recommended: Google Colab)

1. Open Google Colab: [https://colab.research.google.com](https://colab.research.google.com)
2. Create a new notebook and set runtime to GPU: `Runtime → Change runtime type → GPU`.
3. Upload `question1.ipynb` or copy-paste the provided notebook cells into a new Colab notebook.
4. Run all cells **Top → Bottom**. The notebook will:

   * download CIFAR-10,
   * train/validate the ViT,
   * checkpoint the best model (e.g., `best.pth`),
   * write a small results file (e.g., `results.txt` or `results.json`) with final `test_acc` and `best_val_acc`.
5. Save the executed notebook (with outputs) and push to GitHub as `question1.ipynb`.

Why Colab? It provides a stable Linux GPU environment and avoids Windows-specific DLL issues (e.g., Pillow `_imaging` errors).

---

# 4. Minimal dependencies

(Colab already has most; if running locally install via `pip`)

```bash
pip install torch torchvision numpy
# optionally: pip install pillow
```

Recommended Python: **3.8+**

---

# 5. Question 1 — (ViT) — Details to include in your submission

## 5.1 What the notebook implements

* Image patching (Conv2d patch projection / non-overlapping).
* Learnable positional embeddings.
* Learnable `[CLS]` token and using its output for classification.
* Transformer encoder stack with:

  * Multi-head self-attention (PyTorch `nn.MultiheadAttention` or custom),
  * MLP head inside each block,
  * LayerNorm and residual connections.
* Classification head (linear layer).
* Training utilities: simple training loop, validation loop, checkpointing.

## 5.2 Baseline / suggested model hyperparameters (present these in README)

* Image size: `32 × 32`
* Patch size: `4` (so patches = 64)
* Embedding dim: `128` (increase to 256/384 for better results if GPU allows)
* Depth: `6` transformer blocks
* Heads: `4`
* Optimizer: `Adam` or `AdamW`
* Learning rate: `3e-4`
* Weight decay: `5e-4`
* Batch size: `128`
* Epochs: `20` (for assignment quick runs); increase to `80–200` for best accuracy
* Data augmentation: `RandomCrop(32, padding=4)`, `RandomHorizontalFlip`, `Normalize`

> Put your *best model configuration* and the final values you used into the README before submission.

## 5.3 Outputs the notebook produces

* `best.pth` (model checkpoint saved when validation accuracy improves).
* `results.txt` or `results.json` with:

  * `best_val_acc` (validation accuracy at best checkpoint)
  * `test_acc` (final test accuracy using best checkpoint)

Record these numbers and include them in the Google Form submission.

---

# 7. Results table (example — replace with your run numbers)

| Question | Model / Notes      | Patch | Embed | Depth | Heads |  Optimizer |   LR | Epochs |  Test Accuracy (%) |
| -------: | ------------------ | ----: | ----: | ----: | ----: | ---------: | ---: | -----: | -----------------: |
|       Q1 | SimpleViT baseline |     4 |   128 |     6 |     4 | Adam/AdamW | 3e-4 |     20 | 92% |
|       Q2 | (if solved)        |     — |     — |     — |     — |          — |    — |      — | - |

Add your best results before submission.

---

# 8. Troubleshooting (common issues)

### `ImportError: DLL load failed while importing _imaging`

* This comes from a broken **Pillow** installation on Windows. Fixes:

  ```bash
  pip uninstall pillow -y
  pip install --upgrade pillow
  ```

  or use conda:

  ```bash
  conda install -c conda-forge pillow
  ```
* Easiest workaround: run the notebook in **Google Colab** (no DLL issue).

### GPU memory errors

* Reduce `embed_dim`, `depth`, or `batch_size`.
* Use smaller patch size? (Note: smaller patch size increases sequence length and memory.)

### Slow training / debugging

* For quick checks set `epochs = 2–5` and `batch_size = 256`.
* For final runs, increase epochs (80–200) and tune lr schedule.

---

# 9. Furthur imporvement ideas

* Train longer (80–200 epochs) with cosine decay + warmup.
* Increase embedding dimension (256, 384, 512) if GPU memory permits.
* Increase depth (12+ blocks) for more expressive power.
* Use `AdamW` and tune weight decay (0.01–0.1).
* Add label smoothing (0.1).
* Use stronger augmentations: MixUp, CutMix, Cutout, AutoAugment.
* Add stochastic depth (drop-path) in transformer blocks.
* Run multiple seeds and report mean ± std.

---

# 11. Acknowledgements & references

* The ViT architecture is based on: **Dosovitskiy et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale”** (ICLR 2021). Cite this if asked.
* This repo’s code is intentionally short and educational — it focuses on clarity rather than production optimizations.

---

# 12. Contact / notes to grader

If something is missing or you wish to see expanded experiments (longer runs, higher embed_dim, MixUp, label smoothing), please contact me or check the notebook comments — I included notes on where to change hyperparameters.
