from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-1.7B"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

prompt_messages = [
    {"role": "system", "content": "Extract book details as strict JSON. No extra text."},
    {"role": "user", "content": "Finished Dune by Frank Herbert, rated 5/5."},
]
assistant_reply = '{"title": "Dune", "author": "Frank Herbert", "rating": 5}'

prompt_text = tokenizer.apply_chat_template(
    prompt_messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)

full_messages = prompt_messages + [{"role": "assistant", "content": assistant_reply}]
full_text = tokenizer.apply_chat_template(
    full_messages,
    tokenize=False,
    add_generation_prompt=False,
    enable_thinking=False,
)

prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

## Mask prompt tokens to -100 so CrossEntropyLoss only grades the answer
labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]

print(f"Total tokens:  {len(full_ids)}")
print(f"Masked (-100): {labels.count(-100)}")
print(f"Graded tokens: {len(labels) - labels.count(-100)}\n")

print(f"{'IDX':<4} {'TOKEN_ID':<10} {'LABEL':<10} {'DECODED_TOKEN'}")
print("-" * 55)
for idx, (tok_id, lbl) in enumerate(zip(full_ids, labels)):
    decoded = repr(tokenizer.decode([tok_id]))
    tag = "MASKED" if lbl == -100 else str(lbl)
    print(f"{idx:<4} {tok_id:<10} {tag:<10} {decoded}")