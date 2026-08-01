# ============================================================================
# general_chatbot_app_v1.py
# ----------------------------------------------------------------------------
# WHAT THIS FILE DOES (in simple words):
# This is the MAIN app - the "Hallucination-Aware Chatbot" that the user talks to.
# It is a web page built with Streamlit.
#
# When a user types a question, this app:
#   1. Sends the question to the local Qwen2.5-1.5B language model to write an answer.
#   2. While the model writes, it records "confidence" statistics for every word
#      (how sure the model was), and turns them into the 10 features.
#   3. Feeds those 10 features to the trained classifier (classifier.pkl) to get a
#      hallucination probability (0 = safe, 1 = likely made-up).
#   4. Shows the answer, a colour-coded risk badge (LOW / MEDIUM / HIGH), and paints
#      low-confidence words in red.
#   5. An optional "Developer Mode" reveals all the technical numbers for inspection.
#
# In short: it is a normal chatbot PLUS a live "how much should I trust this?" meter.
# ============================================================================

# src/general_chatbot_app_v1.py
# Project 2 General Chatbot Version 1
# GPT/Gemini-style chatbot without PDF upload
# Developer Mode controls whether technical details are shown

# "time" lets us measure how long the model takes to answer.
import time
# "pickle" loads the saved trained classifier from disk.
import pickle
# "numpy" (np) does fast maths on numbers.
import numpy as np
# "streamlit" (st) builds the interactive web page / chat interface.
import streamlit as st
# "torch" (PyTorch) runs the neural-network language model.
import torch
# Tools from Hugging Face to load the tokenizer and the language model.
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# 1. CONFIG
# =========================
# The name of the local language model to load.
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
# Where the trained hallucination classifier is stored.
CLASSIFIER_PATH = r"data\classifier.pkl"

# Default cut-off: a word with log-probability below this counts as "low confidence" (paint it red).
DEFAULT_LOW_LOGPROB_THRESHOLD = -5.0


# =========================
# 2. LOAD MODEL + CLASSIFIER
# =========================
# "@st.cache_resource" tells Streamlit to load the model only ONCE and reuse it (loading is slow).
@st.cache_resource
def load_llm():
    # Load the tokenizer, which turns text into tokens the model understands (and back).
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Load the actual language model.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,   # use 16-bit numbers = faster and less memory
        device_map="auto"            # automatically use the GPU if one is available
    )

    # Put the model in "evaluation" mode (we are using it, not training it).
    model.eval()
    # Hand back both the tokenizer and the model.
    return tokenizer, model


# Load the classifier only once and reuse it.
@st.cache_resource
def load_classifier():
    # Open the saved model file in binary read mode.
    with open(CLASSIFIER_PATH, "rb") as f:
        # Load back the trained model AND the list of feature names (saved together during training).
        clf, feature_cols = pickle.load(f)

    # Hand back both.
    return clf, feature_cols


# Actually load the language model and the classifier now, so they are ready to use.
tokenizer, model = load_llm()
clf, feature_cols = load_classifier()


# =========================
# 3. PROMPT
# =========================
# Build the instruction text we send to the model, wrapping the user's question in a neutral prompt.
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
# This function makes the model write an answer AND collects the confidence statistics for it.
def generate_with_tech(prompt: str, max_new_tokens: int, low_threshold: float):
    # Note the start time so we can measure how long generation takes.
    start = time.time()

    # Turn the prompt text into model inputs and move them to the model's device (GPU/CPU).
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # "no_grad" = we are not training, so skip the extra maths that training needs (faster).
    with torch.no_grad():
        # Ask the model to generate the answer.
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,     # most words it may produce
            do_sample=False,                   # deterministic: always pick the most likely word
            return_dict_in_generate=True,      # give us extra details, not just the text
            output_scores=True                 # give us the per-word probability scores (needed for features)
        )

    # How many seconds generation took.
    latency = time.time() - start

    # The generated answer tokens are everything AFTER the prompt tokens.
    gen_ids = out.sequences[0][inputs["input_ids"].shape[1]:]
    # Turn those tokens back into readable text (skipping hidden special tokens), trimmed.
    answer_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    # Empty lists we will fill with a value for each generated word.
    token_logprobs = []   # confidence (log-probability) of each chosen word
    token_entropy = []    # uncertainty at each step
    token_margin = []     # how far ahead the top word was over the second word
    tokens = []           # the readable text of each word (for red highlighting)

    # Go through every generated word together with its score.
    for step_logits, token_id in zip(out.scores, gen_ids):
        # The raw model scores for every possible next word at this step.
        logits = step_logits[0]
        # Turn those raw scores into probabilities (they add up to 1).
        probs = torch.softmax(logits, dim=-1)

        # Log-probability of the word the model actually chose (higher = more confident). 1e-12 avoids log(0).
        lp = float(torch.log(probs[int(token_id)] + 1e-12).item())
        token_logprobs.append(lp)

        # Entropy = how spread out the probabilities were (high = the model was unsure).
        ent = float((-probs * torch.log(probs + 1e-12)).sum().item())
        token_entropy.append(ent)

        # Find the two most likely words and measure the gap between them (the "margin").
        top2 = torch.topk(probs, k=2)
        margin = float((top2.values[0] - top2.values[1]).item())
        token_margin.append(margin)

        # Decode this token for display. Hide special/EOS tokens (e.g. <|endoftext|>)
        # so they don't show up in the answer. Features above are left unchanged so
        # they still match how the training data was built.
        tid = int(token_id)
        # Turn this single token into its text.
        tok_str = tokenizer.decode([tid])
        # If it is a hidden/special token, replace its text with nothing so it is not shown.
        if tid in tokenizer.all_special_ids:
            tok_str = ""
        # Keep the (possibly blanked) word text for display.
        tokens.append(tok_str)

    # Turn the confidence lists into numpy arrays for easy maths (use [0.0] if the answer was empty).
    lps = np.array(token_logprobs) if token_logprobs else np.array([0.0])
    ents = np.array(token_entropy) if token_entropy else np.array([0.0])
    margins = np.array(token_margin) if token_margin else np.array([0.0])

    # Summarise all the per-word numbers into the 10 answer-level features the classifier expects.
    feats = {
        "mean_logprob": float(lps.mean()),                          # average confidence
        "min_logprob": float(lps.min()),                            # lowest confidence word
        "std_logprob": float(lps.std()),                            # how much confidence varied
        "mean_entropy": float(ents.mean()),                         # average uncertainty
        "max_entropy": float(ents.max()),                           # highest uncertainty point
        "mean_margin": float(margins.mean()),                       # average decisiveness
        "min_margin": float(margins.min()),                         # least decisive point
        "frac_low_logprob": float((lps < low_threshold).mean()),    # share of low-confidence words
        "length_tokens": int(len(token_logprobs)),                  # how many words the answer had
        "refusal": int("not enough information" in answer_text.lower()),  # did the model refuse? (1/0)
        "latency_seconds": float(latency),                          # how long it took (extra info, not a feature)
    }

    # Extra technical details about this call, shown only in Developer Mode.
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

    # Hand back everything the app needs: the answer, per-word text, per-word confidences, features, and call info.
    return answer_text, tokens, token_logprobs, feats, call_info


# =========================
# 5. HIGHLIGHTING
# =========================
# Make text safe to show inside a web page by replacing characters that have special HTML meaning.
def html_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


# Build the answer as HTML, wrapping any low-confidence word in red styling.
def highlight_tokens_html(tokens, token_logprobs, threshold):
    # Start with an empty string we will add to, word by word.
    highlighted = ""

    # Go through each word together with its confidence value.
    for token, lp in zip(tokens, token_logprobs):
        # Make the word safe for HTML.
        safe_token = html_escape(token)

        # If this word's confidence is below the threshold, wrap it in bold red.
        if lp < threshold:
            highlighted += (
                f"<span style='color:red; font-weight:bold;' title='low logprob: {lp:.3f}'>"
                f"{safe_token}</span>"
            )
        # Otherwise just add the plain word.
        else:
            highlighted += safe_token

    # Return the full highlighted answer.
    return highlighted


# =========================
# 6. RISK LEVEL
# =========================
# Turn the hallucination probability into a simple word: HIGH, MEDIUM, or LOW.
def risk_level_from_probability(prob: float):
    # 0.70 or above = HIGH risk.
    if prob >= 0.70:
        return "HIGH"
    # 0.40 to 0.69 = MEDIUM risk.
    elif prob >= 0.40:
        return "MEDIUM"
    # Below 0.40 = LOW risk.
    else:
        return "LOW"


# Build the coloured risk badge (a small box) shown above the answer.
def risk_badge_html(level: str, prob: float):
    # Pick red colours + a red dot for HIGH risk.
    if level == "HIGH":
        color = "#f8d7da"
        border = "#dc3545"
        icon = "🔴"
    # Pick yellow colours + a yellow dot for MEDIUM risk.
    elif level == "MEDIUM":
        color = "#fff3cd"
        border = "#ffc107"
        icon = "🟡"
    # Pick green colours + a green dot for LOW risk.
    else:
        color = "#d1e7dd"
        border = "#198754"
        icon = "🟢"

    # Return the badge as a styled HTML box showing the risk level and the exact probability.
    return (
        f"<div style='background:{color}; border-left:6px solid {border}; "
        f"padding:12px; border-radius:8px; margin-bottom:12px;'>"
        f"<b>{icon} Hallucination Risk: {level}</b><br>"
        f"Probability: {prob:.4f}"
        f"</div>"
    )


# Show a collapsible panel with all the technical numbers (only used in Developer Mode).
def render_technical_details(details):
    # A click-to-expand section titled as below.
    with st.expander("Show Technical Details for this Answer"):
        # Show the plain answer text.
        st.subheader("Raw Answer")
        st.write(details["raw_answer"])

        # Show the classifier's decision, probability, and risk level.
        st.subheader("Classifier Result")
        st.write(f"Prediction: {details['prediction']}")
        st.write(f"Probability: {details['probability']:.4f}")
        st.write(f"Risk Level: {details['risk_level']}")

        # Show the full set of extracted features as JSON.
        st.subheader("Technical Parameters")
        st.json(details["features"])

        # Show the exact numbers that were fed into the classifier.
        st.subheader("Classifier Input Vector")
        st.write(details["classifier_input"])

        # Show the model/hardware details.
        st.subheader("Model / Local Inference Details")
        st.json(details["call_info"])

        # A short plain-English explanation of what the main features mean.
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
# Set the browser tab title, icon, and use the full page width.
st.set_page_config(
    page_title="Hallucination-Aware Chatbot",
    page_icon="🤖",
    layout="wide"
)

# The big heading at the top of the page.
st.title("Hallucination-Aware Chatbot")

# A short grey description line under the title.
st.caption(
    "Ask any question directly. The system answers like a chatbot and highlights high-risk low-confidence tokens in red."
)

# Everything inside this block appears in the left-hand sidebar.
with st.sidebar:
    # Sidebar heading.
    st.header("Settings")

    # A slider to choose the maximum answer length (20 to 300 words, default 100).
    max_new_tokens = st.slider(
        "Max answer tokens",
        min_value=20,
        max_value=300,
        value=100,
        step=10
    )

    # A slider to choose the red-highlight cut-off (how strict the "low confidence" line is).
    low_lp_threshold = st.slider(
        "Low-confidence highlight threshold",
        min_value=-12.0,
        max_value=-1.0,
        value=DEFAULT_LOW_LOGPROB_THRESHOLD,
        step=0.5
    )

    # A horizontal divider line.
    st.markdown("---")

    # A checkbox to turn Developer Mode on or off (off by default).
    developer_mode = st.checkbox(
        "Developer Mode",
        value=False,
        help="Show technical parameters and internal model details."
    )

    # A small text list describing what normal users vs developers see.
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

    # A button that clears the conversation history when clicked.
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# If this is the first time the page runs, create an empty list to store chat messages.
if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================
# 8. DISPLAY CHAT HISTORY
# =========================
# Show every message already in the conversation.
for msg in st.session_state.messages:
    # Draw the message bubble for whoever sent it (user or assistant).
    with st.chat_message(msg["role"]):
        # If the message contains HTML (the assistant's rich answer), render it as HTML.
        if msg.get("html", False):
            st.markdown(msg["content"], unsafe_allow_html=True)

            # If Developer Mode is on and this message has technical details, show them too.
            if developer_mode and msg.get("details") is not None:
                render_technical_details(msg["details"])
        # Otherwise it is a plain user message - show it as normal text.
        else:
            st.markdown(msg["content"])


# =========================
# 9. USER INPUT
# =========================
# Show the chat input box at the bottom; whatever the user types goes into "user_question".
user_question = st.chat_input("Ask me anything...")

# This block only runs when the user has actually typed and sent a question.
if user_question:
    # Save the user's message into the conversation history.
    st.session_state.messages.append({
        "role": "user",
        "content": user_question,
        "html": False
    })

    # Immediately show the user's message on screen.
    with st.chat_message("user"):
        st.markdown(user_question)

    # Now build and show the assistant's reply.
    with st.chat_message("assistant"):
        # Show a spinning "loading" message while we work.
        with st.spinner("Generating answer and checking hallucination risk..."):
            # Wrap the question in the neutral prompt.
            prompt = build_prompt(user_question)

            # Generate the answer and collect all the confidence features.
            answer, tokens, lps, feats, call_info = generate_with_tech(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                low_threshold=low_lp_threshold
            )

            # Arrange the 10 features into a single row in the exact order the classifier expects.
            X = np.array([[float(feats.get(c, 0.0)) for c in feature_cols]])

            # Ask the classifier for the probability (0-1) that this answer is hallucinated.
            prob = float(clf.predict_proba(X)[0][1])
            # Convert that to a yes/no prediction (1 if probability is 0.5 or more).
            pred = int(prob >= 0.5)

            # Convert the probability into the LOW / MEDIUM / HIGH label.
            level = risk_level_from_probability(prob)

            # Build the answer HTML with low-confidence words highlighted in red.
            highlighted_answer = highlight_tokens_html(
                tokens=tokens,
                token_logprobs=lps,
                threshold=low_lp_threshold
            )

            # Combine the risk badge, the highlighted answer box, and a small note into one HTML block.
            response_html = f"""
{risk_badge_html(level, prob)}

<div style='border:1px solid #ddd; border-radius:12px; padding:16px; margin-bottom:8px;'>
{highlighted_answer}
</div>

<small>
Red text indicates low-confidence tokens. This is a hallucination risk signal, not absolute proof.
</small>
"""

            # Build a tidy dictionary of just the classifier inputs (for Developer Mode display).
            classifier_input = {c: feats.get(c, 0.0) for c in feature_cols}

            # Bundle all technical details together so they can be shown or stored.
            details = {
                "raw_answer": answer,
                "prediction": "Hallucination" if pred == 1 else "Not Hallucination",
                "probability": prob,
                "risk_level": level,
                "features": feats,
                "classifier_input": classifier_input,
                "call_info": call_info,
            }

            # Show the assistant's rich answer (badge + highlighted text) on screen.
            st.markdown(response_html, unsafe_allow_html=True)

            # If Developer Mode is on, also show the technical details panel.
            if developer_mode:
                render_technical_details(details)

            # Save the assistant's reply (and its details) into the conversation history.
            st.session_state.messages.append({
                "role": "assistant",
                "content": response_html,
                "html": True,
                "details": details
            })
