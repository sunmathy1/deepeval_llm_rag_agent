import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import os
from dotenv import load_dotenv
import google.generativeai as genai
from openai import OpenAI

from deepeval import evaluate
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import AnswerRelevancyMetric

# Load .env keys
load_dotenv()

# ================================
# 1. CONFIGURE API KEYS
# ================================
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env")

genai.configure(api_key=GOOGLE_API_KEY)
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# ================================
# 2. DEFINE API CALL FUNCTIONS
# ================================

import time

def call_gemini(prompt):
    time.sleep(2) # Rate limiting
    try:
        model = genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        print(f"Gemini Error: {e}")
        return "Error"

def call_gpt4o(prompt):
    response = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content

# ================================
# 3. PROMPTS TO TEST
# ================================
prompts = [
    "Explain the benefits of regular exercise.",
    "What is the capital of France?",
    "Summarize the story of Little Red Riding Hood."
]

# ================================
# 4. GET MODEL OUTPUTS
# ================================
gemini_outputs = [call_gemini(p) for p in prompts]
gpt4o_outputs = [call_gpt4o(p) for p in prompts]

# ================================
# 5. PREPARE DEEPEVAL DATASET
# ================================
dataset = EvaluationDataset()
metric = AnswerRelevancyMetric()

for i, prompt in enumerate(prompts):
    # Gemini
    dataset.add_golden(Golden(
        input=prompt,
        expected_output=gemini_outputs[i],
        actual_output=gemini_outputs[i]
    ))

    # GPT-4o
    dataset.add_golden(Golden(
        input=prompt,
        expected_output=gpt4o_outputs[i],
        actual_output=gpt4o_outputs[i]
    ))

from deepeval.test_case import LLMTestCase

# ... (existing imports)

# ...

# ================================
# 6. RUN LLM-AS-JUDGE EVALUATION
# ================================
test_cases = []
for golden in dataset.goldens:
    test_cases.append(LLMTestCase(
        input=golden.input,
        actual_output=golden.actual_output,
        expected_output=golden.expected_output
    ))

results = evaluate(test_cases, metrics=[metric])

# ================================
# 7. PRINT SCORES
# ================================
for r in results:
    print(f"Result type: {type(r)}")
    print(r)
    # print("\nPrompt:", r.input)
    # print("Score:", r.metric_results)
