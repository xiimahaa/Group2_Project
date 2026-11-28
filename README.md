# SIYAQ: Sentiment Analysis and Linguistic Challenge Evaluation

SIYAQ is a binary sentiment-classification project that compares a traditional TF-IDF representation with pretrained sentence embeddings. Both representations are used with a Logistic Regression classifier. The project evaluates overall performance and two linguistic challenges: contrastive language and negation.

## Models
- **Method 1 — TF-IDF + Logistic Regression:** word- and n-gram-based text representation.
- **Method 2 — all-MiniLM-L6-v2 + Logistic Regression:** pretrained sentence embeddings (384 dimensions) followed by Logistic Regression.

## Repository contents
- `SIYAQ_FINAL_Group2.ipynb` — complete Jupyter notebook containing setup, data preparation, both methods, evaluation, error analysis, the Try it cell, and sources.
- `sentiment+labelled+sentences.zip` — UCI Sentiment Labelled Sentences dataset archive.
- `SIYAQ_requirements.txt` — pinned Python package dependencies.

## Dataset
The project uses the **UCI Sentiment Labelled Sentences** dataset. It contains 3,000 labelled reviews from Amazon, IMDb, and Yelp. After preprocessing and duplicate removal, 2,966 reviews remained. The cleaned data were divided into training (2,076), development (445), and test (445) partitions using stratified splitting.

The notebook extracts the dataset archive automatically when the expected dataset folder is not already available beside the notebook.

## Results
All overall results below are calculated on the same held-out test set (445 reviews).

### Overall test-set performance
| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 0.8202 | 0.8202 |
| MiniLM + Logistic Regression | **0.8674** | **0.8673** |

### Linguistic challenge subsets
| Model | Contrastive Accuracy | Contrastive Macro F1 | Negation Accuracy | Negation Macro F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | **0.7778** | **0.7662** | 0.7442 | 0.6641 |
| MiniLM + Logistic Regression | **0.7778** | **0.7662** | **0.8023** | **0.7574** |

**Key finding:** MiniLM achieved higher Accuracy and Macro F1 than TF-IDF on the overall test set and the verified negation subset. Both models achieved identical Accuracy (0.7778) and Macro F1 (0.7662) on the verified contrastive subset. The contrastive subset contains 18 verified examples and the negation subset contains 86 examples. Only four examples overlapped between the subsets, so no separate overlap performance result is reported.

## Environment
- **Execution environment:** Jupyter Notebook (not Google Colab)
- **Python:** 3.10.18
- **Package versions shown in the notebook Setup output:** pandas 2.3.3, NumPy 1.26.4, Matplotlib 3.10.3, scikit-learn 1.7.1, and sentence-transformers 6.2.0.
- An internet connection is required the first time the pretrained `all-MiniLM-L6-v2` model is downloaded from Hugging Face.

## Setup and run instructions
1. Clone or download this repository.
2. Keep `SIYAQ_FINAL_Group2.ipynb`, `SIYAQ_requirements.txt`, and `sentiment+labelled+sentences.zip` in the same project folder.
3. Create and activate a Python 3.10 environment.
4. Install the pinned dependencies:
   ```bash
   python -m pip install -r SIYAQ_requirements.txt
   ```
5. Open `SIYAQ_FINAL_Group2.ipynb` in Jupyter Notebook or JupyterLab.
6. Run the notebook from the first cell to the last cell. The Setup/Data sections install or import the required libraries and extract/load the dataset. The pretrained MiniLM model is downloaded when first loaded if it is not cached.
7. To test a new review, edit `sample_text` in the **Try it** section and run that cell. It returns predictions from both trained models without retraining. Empty or whitespace-only input is handled with a helpful message.

For a clean reproducibility check, restart the kernel and run all cells in order. Keep the notebook outputs visible when submitting.

## Sources
- **Dataset:** [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)
- **Pretrained model:** [Sentence Transformers — all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **Sentence Transformers documentation:** [sbert.net](https://www.sbert.net/)
- **Scikit-learn documentation:** [scikit-learn.org](https://scikit-learn.org/stable/)
