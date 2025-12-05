import sys
import os
from pathlib import Path

# Add the src directory to Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from deepeval import evaluate
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, HallucinationMetric, GEval
from my_app.gemini_apiclient import call_chat_bot
from my_app.sparkfinch_api import ChatAPI
from dotenv import load_dotenv

# Load .env from the parent directory
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
load_dotenv(env_path)

# Define metrics
answer_relevancy_metric = AnswerRelevancyMetric(threshold=0.7)
faithfulness_metric = FaithfulnessMetric(threshold=0.7)
hallucination_metric = HallucinationMetric(threshold=0.5)

correctness_metric = GEval(
    name="Correctness",
    criteria="Determine if the 'actual output' is correct based on the 'expected output'.",
    evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    threshold=0.5
)

metrics = [answer_relevancy_metric, faithfulness_metric, hallucination_metric, correctness_metric]

def test_sparkfinch_chatbot():
    """Test the Sparkfinch chatbot with various queries."""
    
    base_url = os.getenv("BASE_URL")
    username = os.getenv("API_USERNAME")
    password = os.getenv("API_PASSWORD")
    
    print(f"Base URL: {base_url}")
    print(f"Username: {username}")
    print(f"Password: {password}")
    
    # Use environment variables or fallback to hardcoded values
    BASE_URL = base_url or "https://ai-manager-stage-6132686303.asia-south1.run.app"
    USERNAME = username or "admin@techjays.com"
    PASSWORD = password or "Techj@ysAdmin"
    
    sf_bot = ChatAPI(BASE_URL, USERNAME, PASSWORD)
    
    # Define test cases with input, expected output, and retrieval context
    test_data = [
        {
            "input": "Who is sunmathy",
            "expected_output": "I couldn't find any record for an employee or individual named sunmathy in our current data. Could you please check the spelling or provide any additional details that might help narrow down the search?",
            "context": ["I couldn't find any record for an employee or individual named sunmathy in our current data. Could you please check the spelling or provide any additional details that might help narrow down the search?"]
        },
    ]
    
    test_cases = []
    
    print("Running test cases...")
    
    for data in test_data:
        # Get actual output from the chatbot
        print(f"Querying: {data['input']}")
        actual_output = sf_bot.send_message(data["input"])
        print(f"Response: {actual_output}")
        
        test_case = LLMTestCase(
            input=data["input"],
            actual_output=actual_output,
            expected_output=data["expected_output"],
            retrieval_context=data["context"],
            context=data["context"]
        )
        test_cases.append(test_case)
    
    # Run evaluation
    evaluate(test_cases, metrics)