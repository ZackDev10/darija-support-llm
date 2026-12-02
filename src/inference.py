import json
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def run_inference():
    # Paths
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    adapter_path = "./darija-lora-adapter"
    golden_set_path = Path("eval/golden_set.json")
    output_path = Path("eval/reports/finetuned_outputs.json")

    with open(golden_set_path, "r", encoding="utf-8") as f:
        golden_set = json.load(f)

    print("Loading base model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Load base model (using float16 to keep memory footprint low)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    print("Applying Darija LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, adapter_path)

    system_prompt = (
        "Nta support technique dyal application marocaine. Jaweb b Darija b Arabizi "
        "(Latin script m3a 3, 7, 9) b tari9a sahla, mo7tarama w direct bla matkhellat m3a l'fusha."
    )

    results = []
    print(f"Running inference on {len(golden_set)} test cases...")

    for item in golden_set:
        test_case_id = item["test_case_id"]
        user_query = item["user_query"]

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query}
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=150,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

        # Extract only the newly generated text, stripping the prompt
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

        results.append({
            "test_case_id": test_case_id,
            "intent": item["intent"],
            "user_query": user_query,
            "model_identifier": "qwen2.5-1.5b-darija-lora",
            "raw_output": response
        })
        print(f"Processed {test_case_id}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"Finished! Saved results to {output_path}")

if __name__ == "__main__":
    run_inference()
