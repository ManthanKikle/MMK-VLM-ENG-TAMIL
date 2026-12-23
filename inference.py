import os
import urllib.request
from huggingface_hub import hf_hub_download
from PIL import Image
import torch
from transformers import AutoTokenizer

from modeling_gpt import GPTConfig
from modeling_siglip import SiglipVisionConfig
from modeling_vlm import TamilEnVLM
from processing_vlm import PaliGemmaProcessor

# ---- Config ----
VLM_HF_REPO = "ManthanKikle/mmk-vlm-eng-tamil-stage2"
VLM_CKPT_FILE = "vlm_stage2_latest.pt"
TOKENIZER_ID = "zhagaramlabs/ezhuthu-64k"
IMAGE_TOKEN_ID = 64001
NUM_IMAGE_TOKENS = 196
MAX_NEW_TOKENS = 128  # Ceiling, not a forced length
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

hf_token = os.environ.get("HF_TOKEN")

# ---- 1. Download Stage 2 checkpoint ----
ckpt_path = hf_hub_download(
    repo_id=VLM_HF_REPO,
    filename=VLM_CKPT_FILE,
    token=hf_token,
)

# ---- 2. Load Model Architecture + Weights ----
gpt_config = GPTConfig(vocab_size=64128)
vision_config = SiglipVisionConfig()
model = TamilEnVLM(
    gpt_config=gpt_config,
    vision_config=vision_config,
    image_token_id=IMAGE_TOKEN_ID,
)

model.load_pretrained_siglip()

s2_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model.multi_modal_projector.load_state_dict(
    s2_ckpt["multi_modal_projector"], strict=True
)
model.language_model.load_state_dict(s2_ckpt["language_model"], strict=True)
model.to(DEVICE).eval()
print(
    f"Loaded Stage 2 VLM (step={s2_ckpt.get('step')},"
    f" loss={s2_ckpt.get('loss'):.4f})"
)

# ---- 3. Load Tokenizer & Processor ----
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
processor = PaliGemmaProcessor(
    tokenizer, num_image_tokens=NUM_IMAGE_TOKENS, image_size=224
)
print(f"EOS token: {tokenizer.eos_token!r} (id={tokenizer.eos_token_id})")

# ---- 4. Generation Helper (Stops at EOS) ----
@torch.no_grad()
def ask_vlm(
    image_path: str,
    prompt: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = 0.0,  # Greedy is much cleaner for 135M evals
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(text=[prompt], images=[image])
    input_ids = inputs["input_ids"].to(DEVICE)
    pixel_values = inputs["pixel_values"].to(DEVICE)
    eot_id = tokenizer.eos_token_id

    generated_ids = []
    for _ in range(max_new_tokens):
        logits, _ = model(input_ids=input_ids, pixel_values=pixel_values)
        next_logits = logits[:, -1, :].float()

        # Light repetition penalty to reduce looping
        if repetition_penalty != 1.0 and generated_ids:
            for tid in set(generated_ids):
                if next_logits[0, tid] > 0:
                    next_logits[0, tid] /= repetition_penalty
                else:
                    next_logits[0, tid] *= repetition_penalty

        if temperature <= 0.0:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            probs = torch.softmax(next_logits / temperature, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_probs[cum_probs - sorted_probs > top_p] = 0.0
            sorted_probs /= sorted_probs.sum()
            next_token = sorted_idx[
                0, torch.multinomial(sorted_probs[0], num_samples=1)
            ].view(1, 1)

        token_id = next_token.item()
        if eot_id is not None and token_id == eot_id:
            break

        generated_ids.append(token_id)
        input_ids = torch.cat([input_ids, next_token], dim=1)

        if input_ids.size(1) >= gpt_config.block_size:
            break

    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return text, len(generated_ids)

# ---- 5. Run Sample Image Inference ----
img_path = "photos/2.jpg"

en_text, en_len = ask_vlm(img_path, "Describe this image in detail.")
ta_text, ta_len = ask_vlm(img_path, "இந்த படத்தை விரிவாக விவரிக்கவும்.")

print("\n--- Sample Image Inference ---")
print(f"EN ({en_len} tokens): {en_text}")
print(f"\nTA ({ta_len} tokens): {ta_text}")