
# Image Captioning Project

This project implements an end-to-end **Image Captioning System** using:

* **ResNet-50 CNN Encoder**
* **LSTM-based Decoder**
* **BERT Tokenizer** for caption tokenization
* **COCO 2017 dataset** for training & evaluation
* Full evaluation using BLEU, METEOR, ROUGE-L, CIDEr, SPICE

---

## 🔧 Setup & Environment

```
# Create & activate virtual environment
.\venv\Scripts\activate

# Run Python from venv
.\venv\Scripts\python.exe
```

Install required dependencies:

```
pip install torch torchvision transformers nltk tqdm matplotlib pillow
```

---

## 🚀 Training the Model

Train the baseline CNN+LSTM captioning model:

```
python train_baseline.py
```

This:

* Loads COCO training images + captions
* Tokenizes captions using **BERT**
* Trains the model for 10 epochs
* Uses teacher forcing
* Saves checkpoints:

  * `caption_model_epoch1.pth`
  * ...
  * `caption_model_epoch10.pth`

The training script supports **resume training** automatically from an existing checkpoint.

---

## 📊 Evaluate the Model (All Metrics)

Run full evaluation on COCO val2017:

```
python evaluate_baseline_all_metrics.py
```

This script:

* Samples 100 validation images
* Generates captions
* Computes:

  * BLEU-1 to BLEU-4
  * METEOR
  * ROUGE-L
  * CIDEr
  * SPICE
* Saves results:

  * `baseline_metrics.json`
  * `baseline_metrics.png`

---

## 📘 File-by-File Explanation

Below is the full functionality overview of all project files.

### 1. **baseline_model.py**

Defines the entire model:

* **EncoderCNN** (ResNet-50 backbone)
* **DecoderLSTM**
* **CaptionNet** wrapper

Encoder extracts CNN feature vectors, decoder generates captions using LSTM + greedy decoding.

---

### 2. **train_baseline.py**

Full training engine:

* Loads COCO dataset via data_loader.py
* Uses BERT tokenizer
* Implements teacher forcing
* Computes CrossEntropyLoss (ignoring PAD tokens)
* Runs multi-epoch training
* Saves checkpoint per epoch

---

### 3. **data_loader.py**

Creates the dataset pipeline:

* Loads COCO annotation JSON
* Maps image IDs → filenames
* Applies image transforms
* Tokenizes captions using BERT
* Returns:

  * `image`
  * `input_ids`
  * `attention_mask`

---

### 4. **evaluate_baseline_all_metrics.py**

Performs full evaluation:

* Generates captions for 100 random val2017 images
* Computes BLEU, METEOR, ROUGE-L, CIDEr, SPICE
* Saves JSON + bar plot

---

### 5. **evaluate_model_bleu.py**

A lightweight evaluator:

* Computes only **BLEU score**
* Faster than full evaluation
* Good for quick model testing

---

### 6. **generate_caption.py**

Run caption inference for a **single image**:

* Loads model
* Preprocesses input image
* Performs greedy decoding
* Prints generated caption

Used for demonstrations.

---

### 7. **generate_qualitative_examples.py**

Generates **8 qualitative examples** for project report:

* Shows ground-truth captions
* Shows model-generated caption
* Performs simple heuristic analysis (object match, action match, etc.)

---

### 8. **compare_captions.py**

Detailed comparison script:

* Generates caption for a selected image
* Prints all ground-truth captions
* Computes BLEU
* Applies rule-based analysis (missed objects, correct detections)
* Visualizes the image

---

### 9. **view_coco_labels.py**

Dataset inspection tool:

* Shows an image + all its COCO captions
* Useful for debugging

---

### 10. **test_cuda.py**

Checks GPU availability:

* Prints PyTorch version
* Prints CUDA device info

---

### 11. **result_evaluation/**

Stores all evaluation outputs:

* Captions
* JSON metric files
* Plots
* Qualitative examples

---

## 🖼 Generating Captions on Any Image

```
python generate_caption.py
```

Modify the image path inside the script to test custom images.

---

## 📂 Project Structure

```
image_captioning_project/
│   baseline_model.py
│   train_baseline.py
│   evaluate_baseline_all_metrics.py
│   evaluate_model_bleu.py
│   generate_caption.py
│   generate_qualitative_examples.py
│   compare_captions.py
│   view_coco_labels.py
│   test_cuda.py
│   baseline_metrics.json
│   baseline_metrics.png
│
├── data_loader.py
├── data/
│   ├── train2017/
│   ├── val2017/
│   └── annotations/
│
└── result_evaluation/
```

---

## 🎉 Summary

This project implements a full **CNN+LSTM Image Captioning System** with:

* COCO dataset loading
* BERT tokenization
* ResNet feature extraction
* LSTM decoding
* Multi-metric evaluation
* Qualitative & quantitative analysis
* Training + inference utilities


