"""Quick test: does IntentBob produce sensible intent labels?"""

import torch
from reason.model import create_reason_model, load_checkpoint
from reason.bob import IntentBob

model, tokenizer, token_ids = create_reason_model(enable_attn_res=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
load_checkpoint(model, "runs_intent_bob/best_weights.pt", map_location=device)
model.eval()

bob = IntentBob()

questions = [
    "Who is the CEO of Acme Corp?",
    "Why does ice float on water?",
    "Which is bigger, Jupiter or Saturn?",
    "How many employees work in the London office?",
    "What is the recipe for chocolate cake?",
    "What was the GDP of France in 2023?",
]

for q in questions:
    prompt = bob.render_prompt({"question": q})
    ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=80, do_sample=False, pad_token_id=tokenizer.eos_token_id)

    generated = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    parsed = bob.parse_output(generated)

    print(f"Q: {q}")
    print(f"  Type: {parsed['type']} | Complexity: {parsed['complexity']}")
    print(f"  Entities: {parsed['entities']}")
    print(f"  Plan: {parsed['plan']}")
    print()
