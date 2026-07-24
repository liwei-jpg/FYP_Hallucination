# FYP_Hallucination — A Metadata-Driven Hallucination Detection Framework for Locally Deployed Open-Source LLMs

A lightweight, explainable system that estimates the **hallucination risk** of a locally deployed open-source Large Language Model in **real time**, using only metadata derived from the model's own token-level generation statistics — **without retraining the model**.

Final Year Project · Lee Li Wei · Supervisor: Sasa Arsovski · Raffles University, Faculty of AI & Robotics (2026).

## The idea

Locally deployed open-source models expose token-level generation statistics (log probabilities, entropy, probability margins) that cloud APIs usually hide. This project reads those signals **after** each answer, aggregates them into **10 answer-level features**, and classifies hallucination risk with a lightweight **Logistic Regression** model. The trained classifier is integrated into a Streamlit chatbot ("Hallucination-Aware Chatbot") that shows a hallucination probability, a low/medium/high risk level, and highlights low-confidence tokens in red.

## Key results

| Metric | Value |
|---|---|
| Test accuracy | **96.47%** |
| ROC-AUC | **0.9922** |
| F1-score (macro) | 0.97 |
| False negatives (test set of 397) | only 3 |
| Dataset | 1,322 balanced samples (661 grounded / 661 hallucinated), 70:30 split |

The strongest predictor of hallucination is **mean entropy**; confidence- and decisiveness-based features push predictions toward "grounded".

## The 10 features

`mean_logprob`, `min_logprob`, `std_logprob`, `mean_entropy`, `max_entropy`, `mean_margin`, `min_margin`, `frac_low_logprob`, `length_tokens`, `refusal`.

## Repository structure

```
src/
  build_big_dataset_1000.py     # Build the labelled dataset (RAG grounded + hallucinated answers) -> data/features_2000.csv
  train_classifier.py           # Train the Logistic Regression classifier -> data/classifier.pkl (+ metrics, feature importance)
  general_chatbot_app_v1.py     # The Streamlit "Hallucination-Aware Chatbot" (loads classifier.pkl)
  graph.py                      # Feature-importance chart
  api_evaluation.py             # Cross-model behaviour comparison (Qwen vs Gemini 2.5 Flash vs Llama 3.1 8B)
data/
  features_2000.csv             # The training dataset (answer-level features + labels)
  classifier.pkl                # Trained Logistic Regression model + feature columns
  feature_importance.csv, metrics_summary.txt, classification_report.txt, confusion_matrix.png
  questions_1000.csv, checkpoint_1000.json
  pdfs/                         # Source document(s) used for RAG dataset construction
```

## How it works (pipeline)

**Offline — build & train the detector**
1. `build_big_dataset_1000.py` reads a reference PDF from `data/pdfs/`, uses RAG to generate a **grounded** answer (Label 0) and a **hallucinated** answer (Label 1) per question, extracts the 10 token-level features, and writes `data/features_2000.csv`.
2. `train_classifier.py` trains the Logistic Regression classifier and saves `data/classifier.pkl` plus evaluation outputs.

**Online — real-time chatbot inference**
3. `general_chatbot_app_v1.py` runs the Streamlit app. A user asks a question, the local **Qwen2.5-1.5B-Instruct** model generates an answer (FP16, deterministic decoding), the same 10 features are extracted in a single forward pass, and the classifier returns a hallucination probability, risk level, and red-highlighted low-confidence tokens.

## Setup & run

Requires Python 3.10+, a CUDA GPU (recommended), and the Hugging Face model weights (downloaded on first run).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
pip install streamlit torch transformers scikit-learn numpy pandas faiss-cpu sentence-transformers pypdf

# Run the chatbot
streamlit run src/general_chatbot_app_v1.py
```

To rebuild the dataset and retrain:

```bash
python src/build_big_dataset_1000.py      # regenerates data/features_2000.csv
python src/train_classifier.py            # regenerates data/classifier.pkl and metrics
```

## Cross-model evaluation

`api_evaluation.py` submits the same fabricated prompts to the local Qwen model, Gemini 2.5 Flash, and Llama 3.1 8B. On fabricated prompts the cloud models were mostly conservative, while the local Qwen model often produced fluent but unsupported answers — which the proposed detector flagged as HIGH risk. The detector applies only where full token-level metadata is available (local models).

> **Note:** `api_evaluation.py` reads API keys. Do not commit real keys to a public repository — use environment variables or keep this repo private.

## Model

Locally deployed **Qwen/Qwen2.5-1.5B-Instruct** via Hugging Face Transformers + PyTorch. Classifier trained with scikit-learn.
