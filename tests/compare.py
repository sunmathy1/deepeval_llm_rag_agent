import os

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric

# User input
user_input = "What is the capital of France?"

# Chatbot responses
responses = {
    "chatbot_A": "The capital of France is Paris.",
    "chatbot_B": "France's main city is Paris, which is also its capital."
}

expected_output = "Paris"

# Build test cases
test_cases = [
    LLMTestCase(input=user_input, actual_output=resp, expected_output=expected_output, metadata={"model": label})
    for label, resp in responses.items()
]

# Temporary dummy API key so deepeval can initialize even without secrets.
# Replace with a real key or remove once environment variables are set.
os.environ.setdefault("OPENAI_API_KEY", "sk-dummy-placeholder-key")

# Run evaluation
metric = AnswerRelevancyMetric(threshold=0.5)
results = evaluate(test_cases=test_cases, metrics=[metric])

# Print results
for res in results:
    model = res.test_case.metadata["model"]
    try:
        # Access metric results - try multiple common patterns
        score = None
        passed = None
        
        # Pattern 1: res.metrics["AnswerRelevancyMetric"]["score"] (original pattern)
        if hasattr(res, 'metrics') and isinstance(res.metrics, dict):
            metric_name = "AnswerRelevancyMetric"
            if metric_name in res.metrics:
                metric_data = res.metrics[metric_name]
                if isinstance(metric_data, dict):
                    score = metric_data.get('score')
                    passed = metric_data.get('passed', metric_data.get('success'))
                else:
                    score = getattr(metric_data, 'score', None)
                    passed = getattr(metric_data, 'success', getattr(metric_data, 'passed', None))
        
        # Pattern 2: Direct metric access via metric instance
        if score is None and hasattr(res, 'metrics'):
            if isinstance(res.metrics, dict) and metric in res.metrics:
                metric_data = res.metrics[metric]
                score = getattr(metric_data, 'score', None)
                passed = getattr(metric_data, 'success', getattr(metric_data, 'passed', None))
        
        # Pattern 3: Direct attributes on result
        if score is None:
            score = getattr(res, 'score', None)
            passed = getattr(res, 'success', getattr(res, 'passed', None))
        
        if score is not None:
            print(f"{model}: score={score}, passed={passed}")
        else:
            print(f"{model}: Could not access metric results")
    except Exception as e:
        print(f"{model}: Error accessing results - {type(e).__name__}: {e}")
