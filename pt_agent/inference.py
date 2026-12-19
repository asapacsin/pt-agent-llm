"""Generation adapter used by local evaluation and preference mining."""

from __future__ import annotations

from .model import encode_prompt
from .scoring import parse_generated


def generate_one(model, tokenizer, row: dict, max_new_tokens: int) -> tuple[dict, str, list[int]]:
    import torch
    prompt = encode_prompt(tokenizer, row)
    device = next(model.parameters()).device
    ids = torch.tensor(prompt, dtype=torch.long, device=device).unsqueeze(0)
    model.eval()
    with torch.inference_mode():
        out = model.generate(input_ids=ids, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    completion_ids = out[0, len(prompt):].tolist()
    raw = tokenizer.decode(completion_ids, skip_special_tokens=False)
    return parse_generated(raw), raw, completion_ids
