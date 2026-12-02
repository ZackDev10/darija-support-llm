import json
import os
import re
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

SYSTEM_PROMPT = """You are an expert in Moroccan Darija (Arabizi) and software/app technical support.
Generate a JSON object with a single key "cases" containing a list of 20 unique, realistic customer support interactions.

Strict rules:
1. Both "user_query" and "response" MUST be written in Moroccan Darija using Arabizi (Latin letters with numbers like 3, 7, 9 where appropriate).
2. Do NOT use Arabic script or formal Modern Standard Arabic (Fusha).
3. "response" must give a concrete, accurate, polite technical solution that directly resolves the user's issue.
4. Include a clear snake_case "intent" for each item (e.g., auth_login, payment_failed, sync_error, account_settings, notifications, performance_lag).

Return ONLY valid JSON matching this structure:
{
  "cases": [
    {
      "intent": "auth_login",
      "user_query": "nsit lmot de passe dyali w makaywslni hta email bach nbeddlo",
      "response": "Smahlia 3la had lmochkil. Chof dossier Spam wla Courrier indesirable f l'email dyalek, w t2ekked belli ktabti nafs l'email li tsejjelti bih. Ila b9a makaywslk walo, tsenna 5 d9ay9 w 3awed jerrab."
    }
  ]
}
"""


def extract_json_payload(raw_text: str) -> dict | list | None:
    """Safely parse JSON even if wrapped in markdown fences or leading/trailing text."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None


def normalize_cases(payload: dict | list | None) -> list[dict]:
    """Extract and validate case dictionaries with non-empty intent, user_query, and response."""
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict):
        raw_items = payload.get("cases") or payload.get("data") or payload.get("items") or []
        if not isinstance(raw_items, list):
            raw_items = next((v for v in payload.values() if isinstance(v, list)), [])
    else:
        raw_items = []

    valid_cases: list[dict] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        intent = str(item.get("intent", "")).strip()
        user_query = str(item.get("user_query", item.get("query", ""))).strip()
        response = str(item.get("response", item.get("answer", ""))).strip()
        if intent and user_query and response:
            valid_cases.append({
                "intent": intent,
                "user_query": user_query,
                "response": response,
            })
    return valid_cases


def generate_darija_dataset(
    target_batches: int = 20,
    output_path: str = "data/processed/train_expanded.jsonl",
) -> None:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Check your .env file.")

    model_name = os.getenv("GENERATOR_MODEL", "openai/gpt-oss-120b")
    client = Groq(api_key=api_key)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    all_cases: list[dict] = []
    seen_queries: set[str] = set()

    print(f"Generating synthetic Darija dataset using {model_name} ({target_batches} batches)...")

    for batch_idx in range(1, target_batches + 1):
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Generate batch {batch_idx} of 20 with 20 distinct mobile app support cases in Moroccan Arabizi.",
                    },
                ],
                temperature=0.7,
                response_format={"type": "json_object"},
            )

            content = completion.choices[0].message.content or ""
            parsed = extract_json_payload(content)
            batch_cases = normalize_cases(parsed)

            added = 0
            for case in batch_cases:
                dedup_key = case["user_query"].lower()
                if dedup_key not in seen_queries:
                    seen_queries.add(dedup_key)
                    all_cases.append(case)
                    added += 1

            print(f"Batch {batch_idx}/{target_batches}: parsed {len(batch_cases)}, added {added} unique (total: {len(all_cases)})")

        except Exception as exc:
            print(f"Batch {batch_idx}/{target_batches} failed: {exc}")

    with out_file.open("w", encoding="utf-8") as f:
        for case in all_cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")

    print(f"Saved {len(all_cases)} valid cases to {out_file}")


if __name__ == "__main__":
    generate_darija_dataset()
