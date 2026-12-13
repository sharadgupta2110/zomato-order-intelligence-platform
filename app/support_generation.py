"""Deterministic CPU inference using the verified Day 7 model."""

import torch
from transformers import GenerationConfig

from app.triage import local_generator


def generate(prompt, max_tokens=80, choices=(), *, assistant_prefix=None):
    """Decode greedily, optionally constraining a single-token classification."""
    return generate_batch([prompt], max_tokens, choices, assistant_prefix=assistant_prefix)[0]


def generate_batch(prompts, max_tokens=80, choices=(), *, assistant_prefix=None):
    """Batch a group of prompts with the same decoding settings."""
    tokenizer, model = local_generator()
    messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
    if assistant_prefix:
        for conversation in messages:
            conversation.append({"role": "assistant", "content": assistant_prefix})
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=not assistant_prefix,
        continue_final_message=bool(assistant_prefix),
        return_dict=True, return_tensors="pt", padding=True,
        tokenizer_kwargs={"padding_side": "left"},
    )
    with torch.inference_mode():
        if choices:
            encoded = [tokenizer.encode(choice, add_special_tokens=False) for choice in choices]
            if any(len(ids) != 1 for ids in encoded):
                raise ValueError("Classification choices must be single tokens")
            logits = model(**inputs).logits[:, -1, [ids[0] for ids in encoded]]
            return [choices[index] for index in logits.argmax(dim=1).tolist()]
        result = model.generate(**inputs, generation_config=GenerationConfig(
            do_sample=False, max_new_tokens=max_tokens,
            eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        ))
    return [text.strip() for text in tokenizer.batch_decode(
        result[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
    )]
