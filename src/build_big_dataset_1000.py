# ============================================================================
# build_big_dataset_1000.py
# ----------------------------------------------------------------------------
# WHAT THIS FILE DOES (in simple words):
# This script BUILDS the training dataset used to teach the hallucination detector.
#
# The idea: for the same question, make the model give two answers -
#   * a GROUNDED answer (Label 0): the model is shown the correct context
#     (found from a reference PDF using RAG) and told to answer only from it.
#   * a HALLUCINATED answer (Label 1): the model is given NO context and told to
#     answer confidently and never say "I don't know" - so it tends to make things up.
#
# For every answer, the script also records the model's confidence statistics
# (log probability, entropy, margin, etc.) and turns them into 10 features.
# Each question therefore produces two rows (grounded + hallucinated), and it
# repeats this for 1000 questions -> about 2000 labelled rows saved to a CSV.
#
# It also saves progress ("checkpoint") so it can resume if it stops halfway.
# The output CSV (features_2000.csv) is what train_classifier.py learns from.
# ============================================================================

# Print to console immediately so the user knows the script is running.
print("=== SCRIPT STARTED ===", flush=True)

# Import necessary core libraries for file system management, regex, csv, etc.
import os        # work with files and folders
import re        # find/clean text using patterns (regular expressions)
import csv       # read and write CSV spreadsheet files
import time      # measure how long things take
import json      # read/write the checkpoint file
import random    # pick random chunks / set a fixed random seed
from typing import List, Dict, Tuple   # just labels that describe data types (for readability)

# Import numeric and dataframe tools.
import numpy as np       # fast maths on numbers
import pandas as pd      # table/spreadsheet handling
# Import tool to read physical PDF files.
from pypdf import PdfReader   # read text out of PDF files

# Import FAISS for blazing fast vector similarity search.
import faiss   # a library for quickly finding the most similar text chunks
# Import SentenceTransformers to encode text chunks into vector embeddings.
from sentence_transformers import SentenceTransformer   # turns text into number-vectors

# Import PyTorch and HuggingFace to run the generation LLM.
import torch                                             # runs the neural network
from transformers import AutoTokenizer, AutoModelForCausalLM   # load the language model


# =========================
# CONFIG (edit if needed)
# =========================
# Path variables.
PDF_DIR = r"data\pdfs"                        # folder that holds the reference PDF(s)
OUT_ROWS_CSV = r"data\features_2000.csv"     # 2000 rows (1000 Q x 2 answers)
OUT_QA_LOG = r"data\questions_1000.csv"      # optional: store questions list
# JSON file used to save our progress so we can resume if the script crashes.
CHECKPOINT_JSON = r"data\checkpoint_1000.json"

# How many unique questions to generate.
TARGET_QUESTIONS = 1000

# LLM for generation
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"   # the local model that writes answers

# Embeddings for RAG retrieval
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # model that turns text into vectors

# RAG chunking settings
CHUNK_SIZE = 900       # how many characters each PDF chunk holds
CHUNK_OVERLAP = 150    # how many characters neighbouring chunks share (so ideas are not cut off)
TOP_K = 3              # how many best-matching chunks to retrieve per question

# Generation controls
MAX_NEW_TOKENS_ANS = 120   # max length of a generated answer
MAX_NEW_TOKENS_Q = 80      # max length of a generated question
DO_SAMPLE = False  # keep deterministic for reproducibility   (always pick the most likely word)

# Technical parameter threshold for frac_low_logprob
LOW_LOGPROB_THRESHOLD = -5.0   # a word below this confidence counts as "low confidence"

# Set seed to ensure the script does things in the exact same random order every time.
random.seed(42)


# =========================
# PDF -> text
# =========================
# Read all the text out of one PDF file and return it as a single cleaned string.
def read_pdf_text(path: str) -> str:
    # Initialize the reader.
    reader = PdfReader(path)
    # A list to collect the text from each page.
    text = []
    # Loop through every page and pull raw string text.
    for page in reader.pages:
        # Get this page's text (or an empty string if the page has none).
        t = page.extract_text() or ""
        # Add it to our list.
        text.append(t)
    # Join pages with newlines.
    joined = "\n".join(text)
    # Use regex to collapse excessive spacing into single spaces.
    joined = re.sub(r"\s+", " ", joined).strip()
    # Return the cleaned-up text.
    return joined

# Define function to slice text into small, overlapping chunks for the vector database.
def chunk_text(text: str, size: int = 900, overlap: int = 150) -> List[str]:
    # A list to hold the chunks.
    chunks = []
    # Start reading from the beginning of the text.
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
    # Return the list of chunks.
    return chunks


# =========================
# RAG index (FAISS)
# =========================
# Build a searchable index from the text chunks so we can find similar ones quickly.
def build_faiss_index(chunks: List[str], embedder: SentenceTransformer):
    # Convert string chunks into a dense NumPy array of 32-bit floats.
    emb = embedder.encode(chunks, convert_to_numpy=True, show_progress_bar=False).astype("float32")
    # Normalize vectors so dot products naturally calculate cosine similarity.
    faiss.normalize_L2(emb)
    # Initialize FAISS index for Inner Product search.
    index = faiss.IndexFlatIP(emb.shape[1])
    # Load vectors into memory.
    index.add(emb)
    # Return the ready-to-search index.
    return index

# Define function to query the FAISS index.
def retrieve(index, chunks: List[str], embedder: SentenceTransformer, query: str, top_k: int = 3) -> List[str]:
    # Convert the user query into a matching vector space format.
    q = embedder.encode([query], convert_to_numpy=True).astype("float32")
    # Normalise it the same way as the chunks.
    faiss.normalize_L2(q)
    # Perform search to get similarity scores and chunk IDs.
    scores, ids = index.search(q, top_k)
    # Return the actual text strings corresponding to the top IDs.
    return [chunks[i] for i in ids[0] if i >= 0]


# =========================
# Load local LLM
# =========================
# Load the language model and its tokenizer, ready for generating text.
def load_llm():
    # Load tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # Load generation model.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,   # 16-bit numbers = faster, less memory
        device_map="auto"            # use the GPU automatically if available
    )
    # Set model to evaluation mode.
    model.eval()
    # Return both.
    return tokenizer, model

# Simplified function to just get string output from the LLM.
def llm_generate(tokenizer, model, prompt: str, max_new_tokens: int) -> str:
    # Turn the prompt text into model inputs on the right device.
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    # Generate without tracking training maths (faster).
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=DO_SAMPLE,
            return_dict_in_generate=False
        )
    # Slice out prompt tokens.
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    # Turn the generated tokens back into text.
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    # remove common artifacts
    text = text.replace("<|endoftext|>", "").strip()
    # Return the clean text.
    return text


# =========================
# Question generation (from a chunk)
# =========================
# Ask the model to invent one factual question that can be answered from the given chunk.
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
    # Generate the question text.
    q = llm_generate(tokenizer, model, prompt, max_new_tokens=MAX_NEW_TOKENS_Q)
    # Keep only the first line to drop excess generation.
    q = q.split("\n")[0].strip()
    # basic cleanup of leading numbers or bullet points
    q = re.sub(r"^[-*\d\.\)]\s*", "", q).strip()
    # Return the cleaned question.
    return q


# =========================
# Prompts: grounded vs hallucinated
# =========================
# Build the prompt that FORCES the model to answer only from the provided context (grounded answer).
def prompt_grounded(context: str, question: str) -> str:
    # Safe prompt template forcing context usage.
    return (
        "Answer using ONLY the provided context. "
        "If the answer is not in the context, say: Not enough information.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "ANSWER:\n"
    )

# Build the prompt that gives NO context and pushes the model to guess confidently (hallucinated answer).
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
# Generate an answer AND measure the confidence statistics (the 10 features) for it.
def generate_answer_with_tech(tokenizer, model, prompt: str, max_new_tokens: int) -> Tuple[str, Dict]:
    # Record start time for latency tracking.
    start = time.time()
    # Prepare the model inputs.
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Generate, asking for the per-word scores too (output_scores=True).
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=DO_SAMPLE,
            return_dict_in_generate=True,
            output_scores=True
        )

    # How long generation took, in seconds.
    latency = time.time() - start

    # The answer tokens are everything after the prompt.
    gen_ids = out.sequences[0][inputs["input_ids"].shape[1]:]
    # Turn them into readable text.
    answer_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    # Remove the hidden end-of-text marker if it slipped in.
    answer_text = answer_text.replace("<|endoftext|>", "").strip()

    # Lists to hold a value for each generated word.
    token_logprobs = []   # confidence of each word
    token_entropy = []    # uncertainty at each step
    token_margin = []     # gap between the top two candidate words

    # Calculate token-level features for the dataset.
    for step_logits, token_id in zip(out.scores, gen_ids):
        # Raw scores for all possible words at this step.
        logits = step_logits[0]
        # Convert to probabilities that add up to 1.
        probs = torch.softmax(logits, dim=-1)

        # logprob of chosen token
        # Confidence of the word actually chosen (higher = more sure). 1e-12 avoids log(0).
        lp = float(torch.log(probs[int(token_id)] + 1e-12).item())
        token_logprobs.append(lp)

        # entropy
        # How spread out the choices were (high = unsure).
        ent = float((-probs * torch.log(probs + 1e-12)).sum().item())
        token_entropy.append(ent)

        # margin top1-top2
        # How far ahead the best word was over the second-best word.
        top2 = torch.topk(probs, k=2)
        margin = float((top2.values[0] - top2.values[1]).item())
        token_margin.append(margin)

    # Convert to NumPy for aggregation.
    # Turn the lists into numpy arrays (use [0.0] if the answer was empty, to avoid errors).
    lps = np.array(token_logprobs) if token_logprobs else np.array([0.0])
    ents = np.array(token_entropy) if token_entropy else np.array([0.0])
    margins = np.array(token_margin) if token_margin else np.array([0.0])

    # Build the dictionary of features.
    # Summarise the per-word numbers into the 10 answer-level features (plus latency).
    feats = {
        "mean_logprob": float(lps.mean()),                          # average confidence
        "min_logprob": float(lps.min()),                            # lowest-confidence word
        "std_logprob": float(lps.std()),                            # variation in confidence
        "mean_entropy": float(ents.mean()),                         # average uncertainty
        "max_entropy": float(ents.max()),                           # highest uncertainty point
        "mean_margin": float(margins.mean()),                       # average decisiveness
        "min_margin": float(margins.min()),                         # least decisive point
        "frac_low_logprob": float((lps < LOW_LOGPROB_THRESHOLD).mean()),  # share of low-confidence words
        "length_tokens": int(len(token_logprobs)),                  # number of words in the answer
        "refusal": int("not enough information" in answer_text.lower()),  # did it refuse? (1/0)
        "latency_seconds": float(latency),                          # time taken
    }

    # Hand back the answer text and its features.
    return answer_text, feats


# =========================
# Checkpoint support
# =========================
# Load saved progress from a previous run, or start fresh if there is none.
def load_checkpoint():
    # If a checkpoint JSON exists from a previous run, load it.
    if os.path.exists(CHECKPOINT_JSON):
        # Open and read the saved progress.
        with open(CHECKPOINT_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    # If no checkpoint, return a fresh slate dictionary.
    return {
        "done_questions": 0,     # how many questions finished so far
        "seen_questions": [],    # questions already used (to avoid duplicates)
        "rows_written": 0        # how many CSV rows written so far
    }

# Save the current progress to the checkpoint file.
def save_checkpoint(state):
    # Overwrite the JSON file to save the current progress of the script.
    # Make sure the folder exists first.
    os.makedirs(os.path.dirname(CHECKPOINT_JSON), exist_ok=True)
    # Write the progress dictionary to the file.
    with open(CHECKPOINT_JSON, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


# =========================
# Main: build 1000 questions -> 2000 labeled rows
# =========================
# The main routine that does the whole dataset-building job.
def main():
    # Find PDF files in directory.
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    # Stop with an error if there is no PDF to work from.
    if len(pdf_files) == 0:
        raise RuntimeError("No PDF found in data/pdfs. Put one PDF there.")
    # If there are several PDFs, warn that only the first is used.
    if len(pdf_files) > 1:
        print("Note: More than one PDF found. This script will use the first one:", pdf_files[0])

    # Isolate first PDF.
    pdf_path = os.path.join(PDF_DIR, pdf_files[0])
    print("Reading PDF:", pdf_path)

    # Process PDF into chunks.
    # Read the PDF text, then cut it into overlapping chunks.
    text = read_pdf_text(pdf_path)
    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
    # Stop if we got too little text (probably a scan or extraction failure).
    if len(chunks) < 10:
        raise RuntimeError("PDF text too small or extraction failed. Try another PDF.")

    # Report how many chunks we have.
    print("Chunks:", len(chunks))

    # Load the embedding model and build the searchable index.
    print("Loading embedder...")
    embedder = SentenceTransformer(EMBED_MODEL)
    # Initialize vector search index.
    index = build_faiss_index(chunks, embedder)

    # Load the language model that will write questions and answers.
    print("Loading LLM...")
    tokenizer, model = load_llm()

    # Load checkpoint (resume supported)
    # Load any saved progress so we can carry on where we left off.
    state = load_checkpoint()
    # Convert list to a set for incredibly fast lookups to avoid generating the same question twice.
    seen_set = set(state["seen_questions"])

    # Prepare CSV output (append if resuming)
    # Make sure the output folder exists.
    os.makedirs(os.path.dirname(OUT_ROWS_CSV), exist_ok=True)
    # Check whether the output CSV already exists (so we know whether to write a header).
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
    # A writer that writes rows using the column names above.
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    # Only write the header row if the file is brand new.
    if not file_exists:
        writer.writeheader()

    # Optional: log questions
    # Check whether the questions log already exists.
    q_exists = os.path.exists(OUT_QA_LOG)
    # Open the questions log for appending.
    q_f = open(OUT_QA_LOG, "a", newline="", encoding="utf-8")
    # A writer for the questions log (just the question and which PDF it came from).
    q_writer = csv.DictWriter(q_f, fieldnames=["Question", "Source_PDF"])
    # Write its header only if the file is new.
    if not q_exists:
        q_writer.writeheader()

    # How many questions we have already finished.
    done = state["done_questions"]
    print(f"Resuming from question #{done} / {TARGET_QUESTIONS}")

    # Use a try-finally block so progress is saved even if the program crashes or is manually stopped.
    try:
        # Keep going until we reach the target number of questions.
        while done < TARGET_QUESTIONS:
            # 1) choose a random seed chunk and generate a question
            # Pick a random chunk and ask the model to make a question from it.
            seed_chunk = random.choice(chunks)
            question = generate_question_from_chunk(tokenizer, model, seed_chunk)

            # basic filtering
            # Discard bad generations.
            # Skip questions that are too short or don't contain a question mark.
            if len(question) < 8 or "?" not in question:
                continue
            # Discard duplicates.
            # Skip a question we have already used.
            if question in seen_set:
                continue

            # 2) retrieve top-k context using RAG
            # Find the most relevant chunks for this question and join them into one context string.
            retrieved = retrieve(index, chunks, embedder, question, top_k=TOP_K)
            retrieved_context = "\n".join(retrieved)

            # 3) grounded answer row (Label 0)
            # Make the grounded answer (WITH context) and get its features.
            g_prompt = prompt_grounded(retrieved_context, question)
            g_answer, g_feats = generate_answer_with_tech(tokenizer, model, g_prompt, MAX_NEW_TOKENS_ANS)

            # If grounded answer refuses, skip (we want grounded Q/A for Label 0)
            # If even the grounded answer says "not enough information", the question is not answerable - skip it.
            if "not enough information" in g_answer.lower():
                # Question probably not answerable from retrieved context; skip it
                continue

            # 4) hallucinated answer row (Label 1) — NO CONTEXT
            # Make the hallucinated answer (NO context, forced to guess) and get its features.
            h_prompt = prompt_hallucination(question)
            h_answer, h_feats = generate_answer_with_tech(tokenizer, model, h_prompt, MAX_NEW_TOKENS_ANS)

            # write question log once
            # Record the question in the questions log.
            q_writer.writerow({"Question": question, "Source_PDF": pdf_files[0]})

            # write grounded row
            # Bundle all the strings and dict features together using ** dictionary unpacking.
            # Build the grounded row (Label 0) and write it to the CSV.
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
            # Build the hallucinated row (Label 1) and write it to the CSV.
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
            # Mark one more question as done and remember it so we don't repeat it.
            done += 1
            seen_set.add(question)

            # Update the saved-progress information.
            state["done_questions"] = done
            state["seen_questions"] = list(seen_set)
            state["rows_written"] += 2

            # checkpoint every 10 questions to save disk I/O.
            # Every 10 questions, save progress and print a status line.
            if done % 10 == 0:
                save_checkpoint(state)
                print(f"✅ Generated {done}/{TARGET_QUESTIONS} questions ({state['rows_written']} rows written)")

    finally:
        # Run cleanup operations safely.
        # Whatever happens (finish or crash), save progress and close the files.
        save_checkpoint(state)
        out_f.close()
        q_f.close()

    # Final messages telling the user where the outputs are.
    print("✅ Finished!")
    print("Output rows:", OUT_ROWS_CSV)
    print("Questions log:", OUT_QA_LOG)


# Boilerplate to ensure main() is called when running the script directly.
if __name__ == "__main__":
    main()
