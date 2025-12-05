# Simple evaluation without installing deepeval or any library

from difflib import SequenceMatcher

def relevancy_score(expected, actual):
    return SequenceMatcher(None, expected.lower(), actual.lower()).ratio()

def faithfulness_score(expected, actual):
    # simple check: is the expected answer present in the actual
    return 1.0 if expected.lower() in actual.lower() else 0.0

# Question
user_input = "What is the capital of France?"
expected_output = "Paris"

# 5 Chatbot responses
responses = {
    "chatbot_A": "The capital of France is Paris.",
    "chatbot_B": "France's main city is Paris.",
    "chatbot_C": "I think it's London?",
    "chatbot_D": "Paris, France — known for the Eiffel Tower.",
    "chatbot_E": "The capital is a very famous city."
}

# Evaluate
print("\n=== Evaluation Results ===")
for model, resp in responses.items():
    r_score = relevancy_score(expected_output, resp)
    f_score = faithfulness_score(expected_output, resp)
    passed = r_score >= 0.5 and f_score >= 0.5

    print(f"\n{model}:")
    print(f"  Response: {resp}")
    print(f"  Relevancy Score: {r_score:.2f}")
    print(f"  Faithfulness Score: {f_score:.2f}")
    print(f"  Passed: {passed}")
