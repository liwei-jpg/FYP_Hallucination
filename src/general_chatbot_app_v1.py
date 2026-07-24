# src/general_chatbot_app_v1.py
# Project 2 General Chatbot Version 1
# GPT/Gemini-style chatbot without PDF upload
# Developer Mode controls whether technical details are shown

import time
import pickle
import numpy as np
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# 1. CONFIG
# =========================
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
CLASSIFIER_PATH = r"data\classifier.pkl"

DEFAULT_LOW_LOGPROB_THRESHOLD = -5.0


# =========================
# 2. LOAD MODEL + CLASSIFIER
# =========================
@st.cache_resource
def load_llm():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    model.eval()
    return tokenizer, model


@st.cache_resource
def load_classifier():
    with open(CLASSIFIER_PATH, "rb") as f:
        clf, feature_cols = pickle.load(f)

    return clf, feature_cols


tokenizer, model = load_llm()
clf, feature_cols = load_classifier()


# =========================
# 3. PROMPT
# =========================
def build_prompt(user_question: str) -> str:
    return (
        "You are a helpful AI assistant. "
        "Answer the user's question clearly and naturally.\n\n"
        f"User question:\n{user_question}\n\n"
        "Answer:"
    )


# =========================
# 4. GENERATION + TECHNICAL FEATURE EXTRACTION
# =========================
def generate_with_tech(prompt: str, max_new_tokens: int, low_threshold: float):
    start = time.time()

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True
        )

    latency = time.time() - start

    gen_ids = out.sequences[0][inputs["input_ids"].shape[1]:]
    answer_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    token_logprobs = []
    token_entropy = []
    token_margin = []
    tokens = []

    for step_logits, token_id in zip(out.scores, gen_ids):
        logits = step_logits[0]
        probs = torch.softmax(logits, dim=-1)

        lp = float(torch.log(probs[int(token_id)] + 1e-12).item())
        token_logprobs.append(lp)

        ent = float((-probs * torch.log(probs + 1e-12)).sum().item())
        token_entropy.append(ent)

        top2 = torch.topk(probs, k=2)
        margin = float((top2.values[0] - top2.values[1]).item())
        token_margin.append(margin)

        # Decode this token for display. Hide special/EOS tokens (e.g. <|endoftext|>)
        # so they don't show up in the answer. Features above are left unchanged so
        # they still match how the training data was built.
        tid = int(token_id)
        tok_str = tokenizer.decode([tid])
        if tid in tokenizer.all_special_ids:
            tok_str = ""
        tokens.append(tok_str)

    lps = np.array(token_logprobs) if token_logprobs else np.array([0.0])
    ents = np.array(token_entropy) if token_entropy else np.array([0.0])
    margins = np.array(token_margin) if token_margin else np.array([0.0])

    feats = {
        "mean_logprob": float(lps.mean()),
        "min_logprob": float(lps.min()),
        "std_logprob": float(lps.std()),
        "mean_entropy": float(ents.mean()),
        "max_entropy": float(ents.max()),
        "mean_margin": float(margins.mean()),
        "min_margin": float(margins.min()),
        "frac_low_logprob": float((lps < low_threshold).mean()),
        "length_tokens": int(len(token_logprobs)),
        "refusal": int("not enough information" in answer_text.lower()),
        "latency_seconds": float(latency),
    }

    call_info = {
        "backend": "local_transformers",
        "model_name": MODEL_NAME,
        "device": str(model.device),
        "dtype": "float16",
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "temperature": "N/A (do_sample=False)",
        "generation_mode": "general_neutral_chatbot",
        "prompt_preview": prompt[:800] + ("..." if len(prompt) > 800 else ""),
    }

    return answer_text, tokens, token_logprobs, feats, call_info


# =========================
# 5. HIGHLIGHTING
# =========================
def html_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def highlight_tokens_html(tokens, token_logprobs, threshold):
    highlighted = ""

    for token, lp in zip(tokens, token_logprobs):
        safe_token = html_escape(token)

        if lp < threshold:
            highlighted += (
                f"<span style='color:red; font-weight:bold;' title='low logprob: {lp:.3f}'>"
                f"{safe_token}</span>"
            )
        else:
            highlighted += safe_token

    return highlighted


# =========================
# 6. RISK LEVEL
# =========================
def risk_level_from_probability(prob: float):
    if prob >= 0.70:
        return "HIGH"
    elif prob >= 0.40:
        return "MEDIUM"
    else:
        return "LOW"


def risk_badge_html(level: str, prob: float):
    if level == "HIGH":
        color = "#f8d7da"
        border = "#dc3545"
        icon = "🔴"
    elif level == "MEDIUM":
        color = "#fff3cd"
        border = "#ffc107"
        icon = "🟡"
    else:
        color = "#d1e7dd"
        border = "#198754"
        icon = "🟢"

    return (
        f"<div style='background:{color}; border-left:6px solid {border}; "
        f"padding:12px; border-radius:8px; margin-bottom:12px;'>"
        f"<b>{icon} Hallucination Risk: {level}</b><br>"
        f"Probability: {prob:.4f}"
        f"</div>"
    )


def render_technical_details(details):
    with st.expander("Show Technical Details for this Answer"):
        st.subheader("Raw Answer")
        st.write(details["raw_answer"])

        st.subheader("Classifier Result")
        st.write(f"Prediction: {details['prediction']}")
        st.write(f"Probability: {details['probability']:.4f}")
        st.write(f"Risk Level: {details['risk_level']}")

        st.subheader("Technical Parameters")
        st.json(details["features"])

        st.subheader("Classifier Input Vector")
        st.write(details["classifier_input"])

        st.subheader("Model / Local Inference Details")
        st.json(details["call_info"])

        st.subheader("Explanation")
        st.markdown(
            """
- **mean_logprob**: average model confidence.
- **mean_entropy**: average model uncertainty.
- **mean_margin**: how decisive the model was between top token choices.
- **frac_low_logprob**: fraction of generated tokens with low confidence.
- **length_tokens**: answer length.
- **refusal**: whether the model refused or said not enough information.

In this general chatbot mode, there is no uploaded PDF or external evidence.
Therefore, hallucination detection is based on generation uncertainty features only.
"""
        )


# =========================
# 7. STREAMLIT CHAT UI
# =========================
st.set_page_config(
    page_title="Hallucination-Aware Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("Hallucination-Aware Chatbot")

st.caption(
    "Ask any question directly. The system answers like a chatbot and highlights high-risk low-confidence tokens in red."
)

with st.sidebar:
    st.header("Settings")

    max_new_tokens = st.slider(
        "Max answer tokens",
        min_value=20,
        max_value=300,
        value=100,
        step=10
    )

    low_lp_threshold = st.slider(
        "Low-confidence highlight threshold",
        min_value=-12.0,
        max_value=-1.0,
        value=DEFAULT_LOW_LOGPROB_THRESHOLD,
        step=0.5
    )

    st.markdown("---")

    developer_mode = st.checkbox(
        "Developer Mode",
        value=False,
        help="Show technical parameters and internal model details."
    )

    st.markdown(
        """
### User View
- Chat answer
- Hallucination probability
- Red highlighted risky words

### Developer Mode
- Technical parameters
- Classifier details
- Model information
"""
    )

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================
# 8. DISPLAY CHAT HISTORY
# =========================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("html", False):
            st.markdown(msg["content"], unsafe_allow_html=True)

            if developer_mode and msg.get("details") is not None:
                render_technical_details(msg["details"])
        else:
            st.markdown(msg["content"])


# =========================
# 9. USER INPUT
# =========================
user_question = st.chat_input("Ask me anything...")

if user_question:
    st.session_state.messages.append({
        "role": "user",
        "content": user_question,
        "html": False
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Generating answer and checking hallucination risk..."):
            prompt = build_prompt(user_question)

            answer, tokens, lps, feats, call_info = generate_with_tech(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                low_threshold=low_lp_threshold
            )

            X = np.array([[float(feats.get(c, 0.0)) for c in feature_cols]])

            prob = float(clf.predict_proba(X)[0][1])
            pred = int(prob >= 0.5)

            level = risk_level_from_probability(prob)

            highlighted_answer = highlight_tokens_html(
                tokens=tokens,
                token_logprobs=lps,
                threshold=low_lp_threshold
            )

            response_html = f"""
{risk_badge_html(level, prob)}

<div style='border:1px solid #ddd; border-radius:12px; padding:16px; margin-bottom:8px;'>
{highlighted_answer}
</div>

<small>
Red text indicates low-confidence tokens. This is a hallucination risk signal, not absolute proof.
</small>
"""

            classifier_input = {c: feats.get(c, 0.0) for c in feature_cols}

            details = {
                "raw_answer": answer,
                "prediction": "Hallucination" if pred == 1 else "Not Hallucination",
                "probability": prob,
                "risk_level": level,
                "features": feats,
                "classifier_input": classifier_input,
                "call_info": call_info,
            }

            st.markdown(response_html, unsafe_allow_html=True)

            if developer_mode:
                render_technical_details(details)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response_html,
                "html": True,
                "details": details
            })