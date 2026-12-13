"""Local CPU generation and validation for support ticket classification."""

from functools import lru_cache
import json
import os


LABELS = ("delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account")
TRIAGE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TRIAGE_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


@lru_cache(maxsize=1)
def local_generator():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = os.environ.get("PARTD_TRIAGE_MODEL", TRIAGE_MODEL)
    return (AutoTokenizer.from_pretrained(path, revision=TRIAGE_REVISION),
            AutoModelForCausalLM.from_pretrained(path, revision=TRIAGE_REVISION,
                                                 use_safetensors=True).eval())


def stub_output(text):
    """Deterministic keyword routing for environments without the local model."""
    rules = (
        ("refund", ("refund", "money back", "reimbursement")),
        ("account", ("log in", "account", "phone number", "otp", "saved address")),
        ("payment_failure", ("deducted", "payment failed", "charged", "declined")),
        ("wrong_item", ("missing", "different dish", "wrong order", "someone else's")),
        ("food_quality", ("stale", "smelled", "hair", "undercooked", "quality")),
        ("delivery_delay", ("late", "rider", "arrived", "delivery time", "waiting")),
    )
    category = next((name for name, words in rules if any(w in text.lower() for w in words)), None)
    return json.dumps({"category": category})


def classify_ticket(text, prompt):
    """Return a valid label or None for malformed generation."""
    if os.environ.get("PARTD_TRIAGE_STUB") == "1":
        output = stub_output(text)
    else:
        import torch
        from transformers import GenerationConfig

        tokenizer, model = local_generator()
        message = prompt.replace("{text}", json.dumps(text, ensure_ascii=False))
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": message}], add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        with torch.inference_mode():
            generated = model.generate(**inputs, generation_config=GenerationConfig(
                do_sample=False, max_new_tokens=32, eos_token_id=model.generation_config.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            ))
        output = tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    try:
        pairs = json.loads(output, object_pairs_hook=list)
        if (isinstance(pairs, list) and len(pairs) == 1
                and isinstance(pairs[0], tuple) and pairs[0][0] == "category"
                and pairs[0][1] in LABELS):
            return pairs[0][1]
    except json.JSONDecodeError:
        pass
    return None
