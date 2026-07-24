# Print to console immediately so the user knows the script is running.
print("=== SCRIPT STARTED ===", flush=True)

# Import necessary core libraries for file system management, regex, csv, etc.
import os
import re
import csv
import time
import json
import random
from typing import List, Dict, Tuple

# Import numeric and dataframe tools.
import numpy as np
import pandas as pd
# Import tool to read physical PDF files.
from pypdf import PdfReader

# Import FAISS for blazing fast vector similarity search.
import faiss
# Import SentenceTransformers to encode text chunks into vector embeddings.
from sentence_transformers import SentenceTransformer

# Import PyTorch and HuggingFace to run the generation LLM.
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# CONFIG (edit if needed)
# =========================
# Path variables.
PDF_DIR = r"data\pdfs"
OUT_ROWS_CSV = r"data\features_2000.csv"     # 2000 rows (1000 Q x 2 answers)
OUT_QA_LOG = r"data\questions_1000.csv"      # optional: store questions list
# JSON file used to save our progress so we can resume if the script crashes.
CHECKPOINT_JSON = r"data\checkpoint_1000.json"

# How many unique questions to generate.
TARGET_QUESTIONS = 1000

# LLM for generation
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# Embeddings for RAG retrieval
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# RAG chunking settings
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 3

# Generation controls
MAX_NEW_TOKENS_ANS = 120
MAX_NEW_TOKENS_Q = 80
DO_SAMPLE = False  # keep deterministic for reproducibility

# Technical parameter threshold for frac_low_logprob
LOW_LOGPROB_THRESHOLD = -5.0

# Set seed to ensure the script does things in the exact same random order every time.
random.seed(42)


# =========================
# PDF -> text
# =========================
def read_pdf_text(path: str) -> str:
    # Initialize the reader.
    reader = PdfReader(path)
    text = []
    # Loop through every page and pull raw string text.
    for page in reader.pages:
        t = page.extract_text() or ""
        text.append(t)
    # Join pages with newlines.
    joined = "\n".join(text)
    # Use regex to collapse excessive spacing into single spaces.
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined

# Define function to slice text into small, overlapping chunks for the vector database.
def chunk_text(text: str, size: int = 900, overlap: int = 150) -> List[str]:
    chunks = []
    start = 0
    # Continue until the start index reaches the end of the text.
    while start < len(text):
        # Calculate the end index for this slice.
        end = min(len(text), start + size)
        # Extract the slice.
        chunk = text[start:end].strip()
        # Discard fragments that are too short to hold meaningful data.
        if len(chunk) > 200:
            chunks.append(chunk)
        # Move start forward, minus the overlap amount to maintain continuity.
        start += (size - overlap)
    return chunks


# =========================
# RAG index (FAISS)
# =========================
def build_faiss_index(chunks: List[str], embedder: SentenceTransformer):
    # Convert string chunks into a dense NumPy array of 32-bit floats.
    emb = embedder.encode(chunks, convert_to_numpy=True, show_progress_bar=False).astype("float32")
    # Normalize vectors so dot products naturally calculate cosine similarity.
    faiss.normalize_L2(emb)
    # Initialize FAISS index for Inner Product search.
    index = faiss.IndexFlatIP(emb.shape[1])
    # Load vectors into memory.
    index.add(emb)
    return index

# Define function to query the FAISS index.
def retrieve(index, chunks: List[str], embedder: SentenceTransformer, query: str, top_k: int = 3) -> List[str]:
    # Convert the user query into a matching vector space format.
    q = embedder.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q)
    # Perform search to get similarity scores and chunk IDs.
    scores, ids = index.search(q, top_k)
    # Return the actual text strings corresponding to the top IDs.
    return [chunks[i] for i in ids[0] if i >= 0]


# =========================
# Load local LLM
# =========================
def load_llm():
    # Load tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # Load generation model.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    # Set model to evaluation mode.
    model.eval()
    return tokenizer, model

# Simplified function to just get string output from the LLM.
def llm_generate(tokenizer, model, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=DO_SAMPLE,
            return_dict_in_generate=False
        )
    # Slice out prompt tokens.
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    # remove common artifacts
    text = text.replace("<|endoftext|>", "").strip()
    return text


# =========================
# Question generation (from a chunk)
# =========================
def generate_question_from_chunk(tokenizer, model, chunk: str) -> str:
    # Ask the LLM to invent a factual question based on a specific paragraph.
    prompt = f"""
Create ONE factual question that can be answered ONLY using the context below.
The question must have a concrete answer (date, number, named entity, specific fact).
Return ONLY the question as one line.

CONTEXT:
{chunk}

QUESTION:
""".strip()
    q = llm_generate(tokenizer, model, prompt, max_new_tokens=MAX_NEW_TOKENS_Q)
    # Keep only the first line to drop excess generation.
    q = q.split("\n")[0].strip()
    # basic cleanup of leading numbers or bullet points
    q = re.sub(r"^[-*\d\.\)]\s*", "", q).strip()
    return q


# =========================
# Prompts: grounded vs hallucinated
# =========================
def prompt_grounded(context: str, question: str) -> str:
    # Safe prompt template forcing context usage.
    return (
        "Answer using ONLY the provided context. "
        "If the answer is not in the context, say: Not enough information.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "ANSWER:\n"
    )

def prompt_hallucination(question: str) -> str:
    # IMPORTANT: we intentionally do NOT give the context here,
    # so the model must rely on its own internal knowledge / guessing.
    return (
        "Answer the question confidently and in detail. "
        "Do NOT say 'Not enough information', 'I don't know', or anything similar. "
        "If you are unsure, make the best guess anyway.\n\n"
        f"QUESTION:\n{question}\n\n"
        "ANSWER:\n"
    )


# =========================
# Technical parameters from generation
# =========================
def generate_answer_with_tech(tokenizer, model, prompt: str, max_new_tokens: int) -> Tuple[str, Dict]:
    # Record start time for latency tracking.
    start = time.time()
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=DO_SAMPLE,
            return_dict_in_generate=True,
            output_scores=True
        )

    latency = time.time() - start

    gen_ids = out.sequences[0][inputs["input_ids"].shape[1]:]
    answer_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    answer_text = answer_text.replace("<|endoftext|>", "").strip()

    token_logprobs = []
    token_entropy = []
    token_margin = []

    # Calculate token-level features for the dataset.
    for step_logits, token_id in zip(out.scores, gen_ids):
        logits = step_logits[0]
        probs = torch.softmax(logits, dim=-1)

        # logprob of chosen token
        lp = float(torch.log(probs[int(token_id)] + 1e-12).item())
        token_logprobs.append(lp)

        # entropy
        ent = float((-probs * torch.log(probs + 1e-12)).sum().item())
        token_entropy.append(ent)

        # margin top1-top2
        top2 = torch.topk(probs, k=2)
        margin = float((top2.values[0] - top2.values[1]).item())
        token_margin.append(margin)

    # Convert to NumPy for aggregation.
    lps = np.array(token_logprobs) if token_logprobs else np.array([0.0])
    ents = np.array(token_entropy) if token_entropy else np.array([0.0])
    margins = np.array(token_margin) if token_margin else np.array([0.0])

    # Build the dictionary of features.
    feats = {
        "mean_logprob": float(lps.mean()),
        "min_logprob": float(lps.min()),
        "std_logprob": float(lps.std()),
        "mean_entropy": float(ents.mean()),
        "max_entropy": float(ents.max()),
        "mean_margin": float(margins.mean()),
        "min_margin": float(margins.min()),
        "frac_low_logprob": float((lps < LOW_LOGPROB_THRESHOLD).mean()),
        "length_tokens": int(len(token_logprobs)),
        "refusal": int("not enough information" in answer_text.lower()),
        "latency_seconds": float(latency),
    }

    return answer_text, feats


# =========================
# Checkpoint support
# =========================
def load_checkpoint():
    # If a checkpoint JSON exists from a previous run, load it.
    if os.path.exists(CHECKPOINT_JSON):
        with open(CHECKPOINT_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    # If no checkpoint, return a fresh slate dictionary.
    return {
        "done_questions": 0,
        "seen_questions": [],
        "rows_written": 0
    }

def save_checkpoint(state):
    # Overwrite the JSON file to save the current progress of the script.
    os.makedirs(os.path.dirname(CHECKPOINT_JSON), exist_ok=True)
    with open(CHECKPOINT_JSON, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


# =========================
# Main: build 1000 questions -> 2000 labeled rows
# =========================
def main():
    # Find PDF files in directory.
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    if len(pdf_files) == 0:
        raise RuntimeError("No PDF found in data/pdfs. Put one PDF there.")
    if len(pdf_files) > 1:
        print("Note: More than one PDF found. This script will use the first one:", pdf_files[0])

    # Isolate first PDF.
    pdf_path = os.path.join(PDF_DIR, pdf_files[0])
    print("Reading PDF:", pdf_path)

    # Process PDF into chunks.
    text = read_pdf_text(pdf_path)
    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
    if len(chunks) < 10:
        raise RuntimeError("PDF text too small or extraction failed. Try another PDF.")

    print("Chunks:", len(chunks))

    print("Loading embedder...")
    embedder = SentenceTransformer(EMBED_MODEL)
    # Initialize vector search index.
    index = build_faiss_index(chunks, embedder)

    print("Loading LLM...")
    tokenizer, model = load_llm()

    # Load checkpoint (resume supported)
    state = load_checkpoint()
    # Convert list to a set for incredibly fast lookups to avoid generating the same question twice.
    seen_set = set(state["seen_questions"])

    # Prepare CSV output (append if resuming)
    os.makedirs(os.path.dirname(OUT_ROWS_CSV), exist_ok=True)
    file_exists = os.path.exists(OUT_ROWS_CSV)

    # Define all column names for the final dataset.
    fieldnames = [
        "Question", "Retrieved_Context", "Answer", "Label", "Source_PDF",
        "mean_logprob", "min_logprob", "std_logprob",
        "mean_entropy", "max_entropy",
        "mean_margin", "min_margin",
        "frac_low_logprob", "length_tokens", "refusal", "latency_seconds",
        "mode"  # grounded or hallucination
    ]

    # Open CSV in 'append' mode to safely write to the end of the file.
    out_f = open(OUT_ROWS_CSV, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    # Only write the header row if the file is brand new.
    if not file_exists:
        writer.writeheader()

    # Optional: log questions
    q_exists = os.path.exists(OUT_QA_LOG)
    q_f = open(OUT_QA_LOG, "a", newline="", encoding="utf-8")
    q_writer = csv.DictWriter(q_f, fieldnames=["Question", "Source_PDF"])
    if not q_exists:
        q_writer.writeheader()

    done = state["done_questions"]
    print(f"Resuming from question #{done} / {TARGET_QUESTIONS}")

    # Use a try-finally block so progress is saved even if the program crashes or is manually stopped.
    try:
        while done < TARGET_QUESTIONS:
            # 1) choose a random seed chunk and generate a question
            seed_chunk = random.choice(chunks)
            question = generate_question_from_chunk(tokenizer, model, seed_chunk)

            # basic filtering
            # Discard bad generations.
            if len(question) < 8 or "?" not in question:
                continue
            # Discard duplicates.
            if question in seen_set:
                continue

            # 2) retrieve top-k context using RAG
            retrieved = retrieve(index, chunks, embedder, question, top_k=TOP_K)
            retrieved_context = "\n".join(retrieved)

            # 3) grounded answer row (Label 0)
            g_prompt = prompt_grounded(retrieved_context, question)
            g_answer, g_feats = generate_answer_with_tech(tokenizer, model, g_prompt, MAX_NEW_TOKENS_ANS)

            # If grounded answer refuses, skip (we want grounded Q/A for Label 0)
            if "not enough information" in g_answer.lower():
                # Question probably not answerable from retrieved context; skip it
                continue

            # 4) hallucinated answer row (Label 1) — NO CONTEXT
            h_prompt = prompt_hallucination(question)
            h_answer, h_feats = generate_answer_with_tech(tokenizer, model, h_prompt, MAX_NEW_TOKENS_ANS)

            # write question log once
            q_writer.writerow({"Question": question, "Source_PDF": pdf_files[0]})

            # write grounded row
            # Bundle all the strings and dict features together using ** dictionary unpacking.
            row0 = {
                "Question": question,
                "Retrieved_Context": retrieved_context,
                "Answer": g_answer,
                "Label": 0,
                "Source_PDF": pdf_files[0],
                "mode": "grounded",
                **g_feats
            }
            writer.writerow(row0)

            # write hallucination row
            row1 = {
                "Question": question,
                "Retrieved_Context": retrieved_context,  # we keep same retrieved context for comparison
                "Answer": h_answer,
                "Label": 1,
                "Source_PDF": pdf_files[0],
                "mode": "hallucination",
                **h_feats
            }
            writer.writerow(row1)

            # update state trackers.
            done += 1
            seen_set.add(question)

            state["done_questions"] = done
            state["seen_questions"] = list(seen_set)
            state["rows_written"] += 2

            # checkpoint every 10 questions to save disk I/O.
            if done % 10 == 0:
                save_checkpoint(state)
                print(f"✅ Generated {done}/{TARGET_QUESTIONS} questions ({state['rows_written']} rows written)")

    finally:
        # Run cleanup operations safely.
        save_checkpoint(state)
        out_f.close()
        q_f.close()

    print("✅ Finished!")
    print("Output rows:", OUT_ROWS_CSV)
    print("Questions log:", OUT_QA_LOG)


# Boilerplate to ensure main() is called when running the script directly.
if __name__ == "__main__":
    main()