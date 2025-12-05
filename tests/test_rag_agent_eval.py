import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from deepeval import evaluate
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import GEval
from my_app.rag_agent import RAGAgent


def test_rag_agent_eval():
    # 1. prepare sample doc and agent
    doc_path = "docs/sample.txt"
    agent = RAGAgent(document_paths=[doc_path], k=3)

    # 2. create test items (goldens)
    test_items = [
        {"input": "What is the typical lifespan for a Golden Retriever?", "expected_output": "The lifespan is typically 10 to 12 years."},
        {"input": "Where did the Golden Retriever breed originate?", "expected_output": "It originated in the Scottish Highlands during Queen Victoria's reign."},
        {"input": "What is the typical weight range for a Golden Retriever?", "expected_output": "The typical weight range for a Golden Retriever is 55-75 pounds."},
        {"input": "What is the typical height range for a Golden Retriever?", "expected_output": "The typical height range for a Golden Retriever is 21-24 inches at the shoulder."},
        {"input": "What is the typical coat color for a Golden Retriever?", "expected_output": "The typical coat color for a Golden Retriever is golden."},
        {"input": "What is the typical temperament of a Golden Retriever?", "expected_output": "The typical temperament of a Golden Retriever is friendly, intelligent, and eager to please."},
        {"input": "What is the typical exercise needs for a Golden Retriever?", "expected_output": "The typical exercise needs for a Golden Retriever is daily walks and playtime to prevent boredom and destructive behaviors."},
        {"input": "What is the typical grooming needs for a Golden Retriever?", "expected_output": "The typical grooming needs for a Golden Retriever is weekly brushing to control shedding and prevent matting."},
        {"input": "What is the typical health concerns for a Golden Retriever?", "expected_output": "The typical health concerns for a Golden Retriever are hip and elbow dysplasia, heart problems, eye conditions, and certain cancers."},
        {"input": "What is the typical responsible breeding and health testing for a Golden Retriever?", "expected_output": "The typical responsible breeding and health testing for a Golden Retriever is annual veterinary check-ups and appropriate vaccinations."},
    ]

    # 3. build LLMTestCase list by calling agent
    test_cases = []
    for item in test_items:
        actual, retrieval_context = agent.answer(item["input"])
        tc = LLMTestCase(
            input=item["input"],
            actual_output=str(actual),
            expected_output=item["expected_output"],
            retrieval_context=retrieval_context,
        )
        test_cases.append(tc)

    # 4. define retriever metrics and run retriever evaluation
    correctness_metric = GEval(
        name="Correctness",
        model="gpt-4o",
        evaluation_params=[
            LLMTestCaseParams.EXPECTED_OUTPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT],
        evaluation_steps=[
            "Check whether the facts in 'actual output' contradicts any facts in 'expected output'",
            "You should also lightly penalize omission of detail, and focus on the main idea",
            "Vague language, or contradicting OPINIONS, are OK"
        ],
    )
    print("Running generator evaluation...")
    evaluate(test_cases, [correctness_metric])

if __name__ == '__main__':
    test_rag_agent_eval()
