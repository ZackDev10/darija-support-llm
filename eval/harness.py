import json
from pathlib import Path
from typing import Dict, List, Any
from .rubric import EvaluationCriteria, EvaluationResult

class DarijaEvalHarness:
    def __init__(self, golden_set_path: Path):
        self.golden_set_path = golden_set_path
        self.golden_set: List[Dict[str, Any]] = self._load_golden_set()

    def _load_golden_set(self) -> List[Dict[str, Any]]:
        if not self.golden_set_path.exists():
            raise FileNotFoundError(f"Golden set missing at {self.golden_set_path}")
        with open(self.golden_set_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def evaluate_test_case(self, test_case: Dict[str, Any], model_output: str, eval_judge_fn, model_name: str) -> EvaluationResult:
        eval_data: EvaluationCriteria = eval_judge_fn(
            query=test_case["user_query"],
            reference=test_case["reference_response"],
            key_points=test_case["key_resolution_points"],
            negative_indicators=test_case["negative_indicators"],
            candidate=model_output
        )
        return EvaluationResult(
            test_case_id=test_case["id"],
            category=test_case["category"],
            model_identifier=model_name,
            user_query=test_case["user_query"],
            model_output=model_output,
            metrics=eval_data
        )

    def summarize_benchmark(self, results: List[EvaluationResult]) -> Dict[str, float]:
        total = len(results)
        if total == 0:
            return {"mean_composite": 0.0, "mean_accuracy": 0.0, "mean_dialect": 0.0, "mean_tone": 0.0}
        avg_composite = sum(r.metrics.composite_score for r in results) / total
        avg_accuracy = sum(r.metrics.accuracy_score for r in results) / total
        avg_dialect = sum(r.metrics.dialect_authenticity_score for r in results) / total
        avg_tone = sum(r.metrics.tone_score for r in results) / total
        return {
            "mean_composite": round(avg_composite, 2),
            "mean_accuracy": round(avg_accuracy, 2),
            "mean_dialect": round(avg_dialect, 2),
            "mean_tone": round(avg_tone, 2),
        }

if __name__ == "__main__":
    base_dir = Path(__file__).parent
    harness = DarijaEvalHarness(base_dir / "golden_set.json")
    print(f"Loaded {len(harness.golden_set)} benchmark cases successfully.")
