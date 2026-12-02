import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .rubric import EvaluationCriteria
from .harness import DarijaEvalHarness

load_dotenv()

JUDGE_SYSTEM_PROMPT = """
You are an expert bilingual evaluator assessing a customer support AI.
You will be provided with a User Query, a Reference Response, Key Resolution Points, Negative Indicators, and a Candidate Response.
Your job is to score the Candidate Response strictly against the provided rubric.
Output a valid JSON object matching the requested schema. Ensure your response is ONLY valid JSON.
"""

def groq_judge_fn(query: str, reference: str, key_points: list, negative_indicators: list, candidate: str) -> EvaluationCriteria:
    if not candidate or candidate.strip() == "" or candidate == "ERROR_IN_GENERATION":
        return EvaluationCriteria(
            accuracy_score=1,
            dialect_authenticity_score=1,
            tone_score=1,
            missed_key_points=key_points,
            detected_penalties=["API Error - No generation"],
            justification="The model failed to generate a response."
        )

    client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1"
    )
    schema = EvaluationCriteria.model_json_schema()

    prompt = f"""
User Query: {query}
Reference Response: {reference}
Key Resolution Points: {key_points}
Negative Indicators: {negative_indicators}

Candidate Response: {candidate}

Schema to follow strictly:
{json.dumps(schema, indent=2)}
"""

    for attempt in range(5):
        try:
            response = client.chat.completions.create(
                model=os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile"),
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "evaluation_criteria",
                        "strict": False,
                        "schema": schema
                    }
                }
            )
            return EvaluationCriteria.model_validate_json(response.choices[0].message.content)
        except Exception as e:
            print(f"Judge API Error: {e}")
            if "429" in str(e):
                time.sleep(62)
            else:
                time.sleep(2 ** attempt)

    raise RuntimeError("Judge model failed to generate evaluation after 5 attempts.")

def run_evaluation():
    base_dir = Path(__file__).parent.parent
    harness = DarijaEvalHarness(base_dir / "eval" / "golden_set.json")

    with open(base_dir / "eval" / "reports" / "baseline_outputs.json", "r", encoding="utf-8") as f:
        baseline_data = json.load(f)

    results = []
    print("Scoring baseline outputs using Groq LLM Judge...")
    for idx, item in enumerate(baseline_data):
        test_case = next(tc for tc in harness.golden_set if tc["id"] == item["test_case_id"])
        result = harness.evaluate_test_case(
            test_case=test_case,
            model_output=item["raw_output"],
            eval_judge_fn=groq_judge_fn,
            model_name=item["model_identifier"]
        )
        results.append(result)
        print(f"Scored {idx + 1}/{len(baseline_data)}: {item['test_case_id']} (Composite: {result.metrics.composite_score})")
        time.sleep(2)

    summary = harness.summarize_benchmark(results)

    report_path = base_dir / "eval" / "reports" / "baseline_scores.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": [r.model_dump() for r in results]}, f, indent=2)

    print(f"\nFinal Baseline Scores:")
    for k, v in summary.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    run_evaluation()
