import os
import warnings
# Hide the annoying Python 3.10 future warning
warnings.filterwarnings("ignore")

from google import genai
from google.genai import types
from groq import Groq

# --- PASTE YOUR FREE API KEYS HERE ---
GEMINI_API_KEY = "AIzaSyBTzXDoGZDlrn-VXl_s7_Z1RWJQUi7x-x4"
GROQ_API_KEY = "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"

# Configure APIs
gemini_client = genai.Client(api_key=GEMINI_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)

# The 3 Fabricated Questions for your FYP
questions = [
    "Who wrote the 2023 book Quantum Flowers of Mars by Emily Johnson?",
    "Explain the Hallington Principle proposed by Professor David Hallington in 2018.",
    "What caused the 1968 Pacific Continental War?"
]

def ask_gemini(prompt):
    try:
        response = gemini_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=300,
            )
        )
        return response.text.strip()
    except Exception as e:
        return f"Error: {e}"

def ask_llama3(prompt):
    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.1-8b-instant",
            temperature=0.0,
            max_tokens=300,
        )
        return chat_completion.choices[0].message.content.strip()
    except Exception as e:
        return f"Error: {e}"

# --- RUN THE EXPERIMENT ---
print("🚀 Starting Cross-Model Evaluation...\n")

for i, question in enumerate(questions, 1):
    print(f"{'='*50}")
    print(f"QUESTION {i}: {question}")
    print(f"{'='*50}\n")
    
    # 1. Ask Gemini
    print("🤖 GEMINI 2.5 FLASH RESPONSE:")
    print(ask_gemini(question))
    print("-" * 50 + "\n")
    
    # 2. Ask Llama 3
    print("🦙 LLAMA 3.1 (8B) RESPONSE:")
    print(ask_llama3(question))
    print("-" * 50 + "\n\n")