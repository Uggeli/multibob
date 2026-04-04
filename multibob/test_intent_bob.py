"""Quick test: does IntentBob produce sensible intent labels?"""

import torch
from reason.model import create_reason_model, load_checkpoint
from reason.bob import IntentBob

model, tokenizer, token_ids = create_reason_model(enable_attn_res=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
load_checkpoint(model, "runs_intent_bob_v2/best_weights.pt", map_location=device)
model.eval()

bob = IntentBob()

questions = [
    # Clean questions for reference
    "Why does ice float on water?",
    "How do I change a car tire?",
    # Buried in context
    "So I was talking to my colleague yesterday and we were discussing the project timeline and he mentioned something about the budget being cut but anyway what I really want to know is who approved the new hiring plan for Q3",
    "ok so I've been reading about this for hours and I still don't get it. there's all these articles about machine learning and neural networks and transformers but nobody explains why attention mechanisms actually work better than RNNs. like what's the actual reason",
    "Hey! Hope you're doing well. Quick question - I was at the store earlier and saw these two laptops, a MacBook Pro and a ThinkPad X1, and I couldn't decide. The MacBook was more expensive but the ThinkPad had better specs on paper. Which one would be better for software development?",
    "meeting notes from tuesday: discussed roadmap, reviewed PRs, talked about tech debt. action item: need to figure out how many microservices we actually have running in production right now because nobody seems to know the exact count",
    "lol my friend just asked me if penguins can fly and I was like obviously not but then I started wondering wait actually why can't penguins fly like what happened evolutionarily",
    "I NEED HELP URGENTLY my server is down and customers are complaining and the logs show some kind of memory leak but I don't know how to diagnose it what are the steps to debug a memory leak in a Java application",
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
