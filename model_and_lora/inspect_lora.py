import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

MODEL_ID = "Qwen/Qwen3-1.7B"
device = "mps"

print(f"Loading {MODEL_ID} in bf16 on {device}...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
).to(device)

lora_config = LoraConfig(
    r = 16, # the thickness of BxA matrix that lora creates
    lora_alpha=32, # how much does the adapter o/p nudge the frozen base model
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    # Increase of (lora_alpha/r) ~ increasing how much finetuning value (BxA) will impact the frozen Ws
    lora_dropout = 0.05,
    bias = "none",
    task_type = "CAUSAL_LM"
)
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()

# Inspect one attention layer to see the injected LoRA A and B matrices
print("\nLayer 0 Self-Attention structure:")
print(model.base_model.model.model.layers[0].self_attn)