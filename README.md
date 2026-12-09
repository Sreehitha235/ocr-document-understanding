# Multi-Model OCR & Document Understanding

An end-to-end pipeline that reads scanned documents and pulls structured key-value data out of them. It combines handwriting recognition (**TrOCR**), printed-text OCR (**PaddleOCR**) and layout-aware token classification (**LayoutLMv3**), and wraps them in a **Gradio** web app that auto-routes each uploaded document to the right model.

Built as the end-semester project for *AI in Natural Language Processing* (Semester 6).

---

## Features

- **Automatic routing** – binarisation and contour analysis decide whether an upload is handwritten or printed, then send it to TrOCR or to the PaddleOCR + LayoutLMv3 path.
- **Handwriting recognition** – TrOCR (vision encoder + text decoder) transcribes handwritten text lines.
- **Printed OCR with fallbacks** – PaddleOCR is the primary engine; EasyOCR or Tesseract are used automatically if PaddleOCR fails to load.
- **Key-value extraction** – LayoutLMv3 labels each OCR'd word as `QUESTION` (key), `ANSWER` (value), `HEADER` or `O` using text, 2-D position and the image together; keys and values are then paired by position.
- **Annotated output** – keys, values and headers are drawn on the page in different colours.
- **Save to table** – selected fields can be saved into an in-app structured table.
- **Evaluation suite** – CER, WER, BLEU, ROUGE-L for OCR; seqeval precision / recall / F1 for key-value extraction.
- **Reproducible** – `seed=42` for splits and training.

## Tech stack

Python · PyTorch · HuggingFace Transformers (`microsoft/layoutlmv3-base`, `microsoft/trocr-small-handwritten`) · Datasets · PaddleOCR · OpenCV · Pillow · jiwer · seqeval · rouge-score · NLTK · scikit-learn · pandas · Matplotlib / Seaborn · Gradio · Kaggle (T4 GPU) for training

## Datasets

| Dataset | Use | Size after preprocessing |
|---|---|---|
| [IAM Handwriting (lines)](https://huggingface.co/datasets/Teklia/IAM-line) | TrOCR | 10,373 lines (8,298 train / 1,037 val / 1,038 test) |
| [FUNSD](https://huggingface.co/datasets/nielsr/funsd-layoutlmv3) | LayoutLMv3 | 199 forms (149 train / 50 test) |
| [CORD](https://huggingface.co/datasets/naver-clova-ix/cord-v2) | Merged with FUNSD for preprocessing and OCR evaluation | 900 receipts |

FUNSD + CORD were normalised to one label set and bounding boxes scaled to 0–1000 (1,099 documents, 879 / 109 / 111 split). Full statistics: `results/dataset_statistics.json`. Datasets are **not** included in this repo; they download from HuggingFace.

## Project structure

```
├── kaggle/                       # Training scripts run on Kaggle (T4 GPU)
│   ├── kaggle_train_layoutlmv3.py
│   └── kaggle_train_trocr.py
├── nlp_ocr_project/
│   ├── preprocessing/            # IAM resizing/splits, FUNSD+CORD merge, dataset stats
│   ├── models/                   # TrOCR, PaddleOCR (with fallbacks), LayoutLMv3 wrappers
│   ├── training/                 # Local fine-tuning scripts (HF Trainer)
│   ├── evaluation/               # Metrics + evaluation scripts
│   └── gui/app.py                # Gradio web app
├── results/
│   ├── training_logs/            # Per-epoch metrics from fine-tuning
│   ├── predictions/              # Sample predictions
│   ├── plots/                    # Dataset distribution plots
│   └── dataset_statistics.json
└── requirements.txt
```

## How to run

```bash
git clone <this-repo-url>
cd <repo-folder>
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

**Launch the web app** (run from the repo root):

```bash
python -m nlp_ocr_project.gui.app
```
Open http://localhost:7860. Without fine-tuned weights the app loads the base HuggingFace models.

**Train the models** – run the scripts in `kaggle/` as notebooks on Kaggle (GPU on), download the output folders and place them in `nlp_ocr_project/models/layoutlmv3_checkpoint/` and `nlp_ocr_project/models/trocr_checkpoint/`.

**Preprocess and evaluate locally**

```bash
python nlp_ocr_project/preprocessing/iam_preprocessor.py
python nlp_ocr_project/preprocessing/funsd_cord_preprocessor.py
python nlp_ocr_project/preprocessing/dataset_stats.py

python nlp_ocr_project/evaluation/evaluate_trocr.py
python nlp_ocr_project/evaluation/evaluate_paddleocr.py
python nlp_ocr_project/evaluation/evaluate_layoutlmv3.py
```

## Results

**LayoutLMv3 key-value extraction (FUNSD test set, 50 forms, entity-level seqeval)** – fine-tuned 10 epochs, lr 5e-5, batch 8:

| Epoch | Precision | Recall | F1 | Token accuracy |
|---|---|---|---|---|
| 1 | 26.4% | 17.5% | 21.1% | 43.1% |
| 4 | 82.3% | 90.1% | 86.0% | 83.3% |
| **8 (best)** | **86.5%** | **90.6%** | **88.5%** | **85.6%** |
| 10 | 86.7% | 89.6% | 88.1% | 84.9% |

**TrOCR handwriting (IAM)** – `trocr-small-handwritten`, fine-tuned 2 epochs:

| Epoch | Val CER | Val WER |
|---|---|---|
| 1 | 79.0% | 79.5% |
| 2 | 40.9% | 42.8% |

The short 2-epoch fine-tune has not converged yet; the pretrained checkpoint scored CER 2.5% / WER 7.8% on a 15-line IAM test sample, so longer training or a lower learning rate is the next step.

Per-epoch logs are in `results/training_logs/`.

## Future work

- Train TrOCR for more epochs and compare against the pretrained baseline on the full test split.
- Fine-tune LayoutLMv3 jointly on FUNSD + CORD.
- Evaluate PaddleOCR on the full CORD test split.
