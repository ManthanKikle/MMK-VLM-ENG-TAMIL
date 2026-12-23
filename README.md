# MMK-VLM-ENG-TAMIL

A bilingual **English–Tamil Vision-Language Model (VLM)** built from scratch in PyTorch. It connects a pretrained **SigLIP** vision encoder to a custom **135M-parameter English–Tamil GPT** backbone using a single linear projection layer, trained in two stages on free-tier Kaggle 2× NVIDIA T4 GPUs.

---

## 1. What Was Used (Components & Stack)

### Models & Tokenizer
* **Vision Encoder (`vision_tower`):** `google/siglip-base-patch16-224` (SigLIP-base Vision Transformer)
  * Image resolution: `224 × 224` RGB, patch size `16 × 16` → produces **196 visual patch tokens** of dimension `768`.
  * 12 Transformer layers, 12 attention heads, `intermediate_size=3072`, `layer_norm_eps=1e-6`.
  * Pretrained weights loaded directly from `model.safetensors` on Hugging Face (dropping `vision_model.head.*` and `position_ids`). Kept **frozen** in both training stages.
* **Multimodal Projector (`multi_modal_projector`):**
  * A single trainable `nn.Linear(768, 768, bias=True)` layer (**590,592 parameters**).
  * Maps SigLIP's 768-d visual patch embeddings directly into the 135M GPT's 768-d token embedding space.
* **Language Backbone (`language_model`):** Custom 135M English–Tamil GPT (`ManthanKikle/gpt2-tamil-english-135m`)
  * `vocab_size=64128`, `block_size=1024`, `n_layer=12`, `n_head=12`, `n_embd=768`.
  * Uses PyTorch `F.scaled_dot_product_attention(..., is_causal=True)`, `GELU(approximate="tanh")`, learned positional embeddings (`wpe`), and weight tying between `wte` and `lm_head`.
* **Tokenizer:** `zhagaramlabs/ezhuthu-64k`
  * Extended with one added special token: `<image>` (token ID `64001`).
  * Image preprocessing uses bicubic resizing to `224×224`, rescaling by `1/255.0`, and normalization with mean `[0.5, 0.5, 0.5]` and std `[0.5, 0.5, 0.5]`.

### Frameworks & Infrastructure
* **Core:** PyTorch, `torch.distributed` (DDP with NCCL), `torchvision`, `transformers`, `datasets`, `huggingface_hub`, `safetensors`, `Pillow`, `numpy`.
* **Compute:** Kaggle free-tier **2× NVIDIA T4 GPUs** (`torchrun --standalone --nproc_per_node=2`), mixed precision (`float16` with `GradScaler` on T4s, `bfloat16` if CC ≥ 8).
* **Artifact Syncing:** Automated checkpoint and log uploads to Hugging Face Hub.

---

## 2. How the VLM Works (Architecture Flow)

1. **Image Processing:** `PaliGemmaProcessor` converts the input image to RGB, resizes it to `224×224` (bicubic), rescales to `[0, 1]`, and normalizes it.
2. **Prompt Formatting:** Prepends exactly **196 `<image>` placeholder tokens** (`ID 64001`) followed by the BOS token (falling back to EOS if `bos_token` is `None`) and the text prompt:
   ```text
   <image> × 196 + <bos> + {prompt}\n
   ```
3. **Embedding Merge (`TamilEnVLM.merge_embeddings`):**
   * Text tokens pass through `language_model.transformer.wte` to get `[B, seq_len, 768]`.
   * Image pixels pass through the frozen `vision_tower` (`torch.no_grad()` to save VRAM and compute) and then `multi_modal_projector` to produce `[B, 196, 768]`.
   * `masked_scatter_` replaces the 196 `<image>` placeholder embeddings in-place with the projected image features.
4. **Language Modeling:**
   * Learned positional embeddings (`wpe`) are added to the merged sequence.
   * The sequence runs through the 12 GPT Transformer blocks, `ln_f`, and `lm_head`.
   * During training, causal cross-entropy loss is computed on shifted logits/labels with `ignore_index=-100` so the 196 image tokens and prompt tokens do not contribute to the loss.

---

## 3. Step-by-Step Training Pipeline

### Stage 0 — Pretrain the 135M English–Tamil LLM
* Pretrained a GPT-2-style 135M model (`modeling_gpt.py`) from scratch using the `zhagaramlabs/ezhuthu-64k` tokenizer.
* Hosted at `ManthanKikle/gpt2-tamil-english-135m` (`ckpt_latest.pt`).

### Stage 1 — Vision–Language Feature Alignment (`vlm-s1 (7).ipynb` / `train_stage1.py`)
* **Goal:** Teach the linear projector to align SigLIP visual features with the GPT embedding space without disturbing the pretrained language model.
* **Trainable Parameters:** **Only `multi_modal_projector`** (590,592 parameters). Both `vision_tower` and `language_model` are frozen via `freeze_for_stage1()`.
* **Dataset:** `damerajee/Llava-pretrain-small` (all 26 Parquet shards, ~12.8 GB downloaded to `/tmp/llava_shards/data`).
* **Hyperparameters & Setup:**
  * Sequence length cap: `max_seq_len = 320`
  * Batch size: `16` per GPU × `grad_accum_steps = 4` × `2 GPUs` = **effective batch size 128**
  * Optimizer: `AdamW(lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)`
  * LR Schedule: Linear warmup (`min(150, max(10, max_steps // 20))`) + cosine decay down to `1e-4`
  * Gradient clipping: `1.0`
  * Checkpointing: Saves `projector_latest.pt` and `log_stage1.txt` every 500 steps (and at the final step) to `ManthanKikle/mmk-vlm-eng-tamil-stage1` with resume support.

### Stage 2 — Multimodal Instruction Fine-Tuning
* **Goal:** Teach the model to follow visual instructions and generate both English and Tamil descriptions.
* **Trainable Parameters:** `multi_modal_projector` + `language_model` unfrozen via `unfreeze_for_stage2()`, while `vision_tower` stays frozen.
* **Output:** Uploaded to `ManthanKikle/mmk-vlm-eng-tamil-stage2` (`vlm_stage2_latest.pt`).

---

## 4. Verification & Testing Scripts

Before running full training, two sanity-check scripts were used:
* **`test_tokenizer.py`:** Verifies the original vocab size of `zhagaramlabs/ezhuthu-64k`, checks `bos_token` / `eos_token`, adds `<image>`, and confirms its token ID (`64001`).
* **`test_vlm.py`:** Initializes `TamilEnVLM`, calls `freeze_for_stage1()`, verifies trainable parameter count (`590,592`), runs a dummy forward/backward pass (`B=2`, 196 image tokens + 10 text tokens), and asserts that gradients exist **only** on `multi_modal_projector` and not on `language_model`.

---

## 5. Inference (`inference.py`)

### Setup
```bash
pip install torch transformers huggingface_hub pillow numpy safetensors
export HF_TOKEN="your_hf_token"   # required if repo is private
```

### Run
Place an image at `photos/2.jpg` (or change `img_path` in `inference.py`) and run:
```bash
python inference.py
```

### What `inference.py` Does
1. Downloads `vlm_stage2_latest.pt` from `ManthanKikle/mmk-vlm-eng-tamil-stage2`.
2. Instantiates `TamilEnVLM`, loads frozen pretrained SigLIP weights, and loads the Stage 2 `multi_modal_projector` and `language_model` state dicts.
3. Uses `PaliGemmaProcessor` with `zhagaramlabs/ezhuthu-64k` to prepare image tensors and prompts.
4. Generates up to `MAX_NEW_TOKENS = 128` tokens autoregressively using **greedy decoding** (`temperature=0.0`) with a light **repetition penalty** (`1.15`), stopping early on `eos_token_id` or `block_size`.
5. Runs both prompts on the sample image:
   * **English:** `"Describe this image in detail."`
   * **Tamil:** `"இந்த படத்தை விரிவாக விவரிக்கவும்."`

---

## 6. Repository Structure

| File | Purpose |
| :--- | :--- |
| `modeling_siglip.py` | SigLIP Vision Transformer (`SiglipVisionConfig`, `SiglipVisionModel`) |
| `modeling_gpt.py` | Custom 135M GPT language model (`GPTConfig`, `GPT`) |
| `modeling_vlm.py` | `TamilEnVLM` wrapper (SigLIP + linear projector + GPT, Stage 1/2 freezing, embedding merge) |
| `processing_vlm.py` | `PaliGemmaProcessor` (image resize/normalize + `<image>` prompt formatting) |
| `inference.py` | Downloads Stage 2 checkpoint and runs EN/TA image captioning |
| `test_tokenizer.py` | Verifies `ezhuthu-64k` vocab and `<image>` token ID |
| `test_vlm.py` | Unit test for Stage 1 shapes, loss, and frozen/unfrozen gradients |
| `vlm-s1 (7).ipynb` | End-to-end Kaggle DDP notebook for Stage 1 alignment training |

---

## 7. Links

* **Base 135M LLM:** `ManthanKikle/gpt2-tamil-english-135m`
* **Vision Encoder:** `google/siglip-base-patch16-224`
* **Tokenizer:** `zhagaramlabs/ezhuthu-64k`
* **Stage 1 Dataset:** `damerajee/Llava-pretrain-small`
* **Stage 1 Checkpoint:** `ManthanKikle/mmk-vlm-eng-tamil-stage1`
* **Stage 2 Checkpoint:** `ManthanKikle/mmk-vlm-eng-tamil-stage2`
