# Emotion Classification of Natural Language

Multi-class text classification across 28 emotion categories using a progression of methods from classical ML to transformer-based deep learning. Achieved **76.74% accuracy on the private test set** (Kaggle competition).

---

## Task

Given a piece of natural language text, predict which of 28 emotion classes it expresses (e.g., joy, sadness, anger, fear, love, surprise, etc.). This is a supervised multiclass classification problem.

**Dataset:** 10,000 labeled training samples, 15,000 test samples (public + private split on Kaggle).

---

## Models & Results

| Model | Approach | Kaggle Public | Kaggle Private |
|---|---|---|---|
| SVM | TF-IDF + RBF kernel, RandomizedSearchCV tuning | 71.46% | — |
| LightGBM | TF-IDF + gradient boosting, RandomizedSearchCV tuning | 58.62% | — |
| CNN | Word embeddings + 1D convolutions, data augmentation | — | — |
| **DistilBERT** | Fine-tuned transformer, AdamW + linear LR decay | **76.76%** | **76.74%** |

The DistilBERT model beat the "Zero Hero" benchmark on the public leaderboard and generalized well to the private test set, with only a 0.02% drop between public and private scores — indicating robust model selection.

---

## Method Summary

### Preprocessing (`TextPreprocessor`)
- Replace `[NAME]` tokens with `person`, URLs with `url`, digits with `number`
- TF-IDF vectorization with tuned parameters: `max_features=5000`, `min_df=2`, `max_df=0.95`, English stopword removal, `use_idf=False`
- Additional handcrafted features: word count, question/exclamation/quotation marks, average word length
- Dimensionality reduction via Truncated SVD (explored but did not improve performance)

### SVM (`SVMTextClassifier`)
- RBF kernel SVM on TF-IDF features
- Hyperparameter search: `C ∈ Uniform(100, 1000)`, `γ ∈ Uniform(0.001, 0.05)` via `RandomizedSearchCV` (50 iterations, 5-fold CV)
- Final parameters: `C=100`, `γ=0.01`
- Handcrafted features and PCA reduction both tested — neither improved over the baseline TF-IDF representation

### LightGBM (`LightGBMTextClassifier`)
- Gradient boosted trees on TF-IDF features
- Hyperparameter search over `num_leaves`, `learning_rate`, `n_estimators`, `max_depth`, `min_data_in_leaf`, `boosting_type`
- Underperformed SVM — tree-based models are less suited to sparse high-dimensional text features

### CNN (`CNNTextClassifier`)
- Learned word embeddings (dim=100) + parallel 1D convolutions with filter sizes [2, 3, 4] and 100 filters each
- Max-over-time pooling, dropout (0.5), cross-entropy loss with class weights for imbalanced labels
- Data augmentation for minority classes: random word deletion and random word swap
- Sentiment-aware stopword removal: negation words (`not`, `no`, `never`, `but`, etc.) preserved

### DistilBERT (fine-tuned)
- `distilbert-base-uncased` from HuggingFace Transformers — a distilled version of BERT retaining 97% of BERT's performance at 40% fewer parameters
- Architecture: DistilBERT encoder → [CLS] token representation → Dropout(0.2) → Linear(768, 28)
- Tokenizer: `DistilBertTokenizer`, `max_length=128`, padding and truncation
- Training: stratified 80/20 train/val split, `AdamW` optimizer (`lr=2e-5`, `correct_bias=False`), linear learning rate decay, gradient clipping (`max_norm=1.0`), 3 epochs
- Best validation model saved and used for final predictions

**Why DistilBERT outperforms bag-of-words methods:** TF-IDF treats each word independently and loses word order and context. Emotions are often expressed through subtle contextual cues — "I can't believe this happened" can be joy or shock depending on surrounding words. DistilBERT's bidirectional attention captures these dependencies, which is critical for fine-grained emotion classification.

---

## Repository Structure

```
emotion-classification/
│
├── main.ipynb          # Full pipeline: preprocessing, training, evaluation, submission
└── README.md
```

**Data files** (not committed — available on Kaggle):
```
train.csv               # 10,000 labeled samples (text, label)
test.csv                # 15,000 test samples (id, text)
sample_submission.csv   # Submission format reference
```

---

## Setup

```bash
pip install pandas numpy scikit-learn lightgbm torch transformers tqdm nltk
```

The notebook was developed and run on Kaggle (GPU accelerator). To run locally, update the data file paths in the data loading cells.

---
