from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.evaluate import evaluate
from deepeval.dataset import EvaluationDataset,Golden


answer_relevancy_metric=AnswerRelevancyMetric()


golden=Golden(
    input="what is the capital of france",
    expected_output="Its paris",
    actual_output="Its paris",
    retrieval_context=["Paris"],

)
dataset=EvaluationDataset([golden])
dataset.add_golden(golden)