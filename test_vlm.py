import torch
from modeling_siglip import SiglipVisionConfig
from modeling_gpt import GPTConfig
from modeling_vlm import TamilEnVLM

# 1. Configs matching SigLIP-base (224px, patch 16) and your 135M GPT
vision_config = SiglipVisionConfig(
    hidden_size=768,
    intermediate_size=3072,
    num_hidden_layers=12,
    num_attention_heads=12,
    num_channels=3,
    image_size=224,
    patch_size=16,
)

gpt_config = GPTConfig(
    block_size=1024,
    vocab_size=64128,
    n_layer=12,
    n_head=12,
    n_embd=768,
)

# 2. Initialize model & freeze for Stage 1
model = TamilEnVLM(gpt_config, vision_config, image_token_id=64001)
model.freeze_for_stage1()

# Count trainable parameters (should ONLY be the projector: 768*768 + 768 = 590,592)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

# 3. Dummy batch: B=2, 196 image tokens + 10 text tokens = 206 tokens
B, T_text = 2, 10
image_tokens = torch.full((B, 196), 64001, dtype=torch.long)
text_tokens = torch.randint(0, 64000, (B, T_text), dtype=torch.long)
input_ids = torch.cat([image_tokens, text_tokens], dim=1)

# Dummy image tensor [B, 3, 224, 224]
pixel_values = torch.randn(B, 3, 224, 224)

# Labels: mask out the 196 image tokens with -100, compute loss only on text tokens
labels = input_ids.clone()
labels[:, :196] = -100

# 4. Run forward + backward pass
logits, loss = model(input_ids=input_ids, pixel_values=pixel_values, labels=labels)
loss.backward()

print("Logits shape:", logits.shape)  # Expected: torch.Size([2, 206, 64128])
print("Loss:", loss.item())
print("Projector grad exists:", model.multi_modal_projector.weight.grad is not None)
print("GPT grad exists (should be False):", model.language_model.transformer.wte.weight.grad is not None)