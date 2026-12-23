import torch
import torch.nn as nn
from torch.nn import functional as F
from modeling_siglip import SiglipVisionConfig, SiglipVisionModel
from modeling_gpt import GPT, GPTConfig  # your existing 135M GPT file


class TamilEnVLM(nn.Module):
    def __init__(
        self,
        gpt_config: GPTConfig,
        vision_config: SiglipVisionConfig,
        image_token_id: int = 64001,
    ):
        super().__init__()
        self.image_token_id = image_token_id

        # 1. Vision Encoder (SigLIP-base: 224px, patch 16 -> 196 tokens of dim 768)
        self.vision_tower = SiglipVisionModel(vision_config)

        # 2. Linear Projector: SigLIP hidden_size (768) -> GPT n_embd (768)
        self.multi_modal_projector = nn.Linear(
            vision_config.hidden_size, gpt_config.n_embd, bias=True
        )

        # 3. Your 135M Tamil-English GPT backbone
        self.language_model = GPT(gpt_config)

    def load_pretrained_gpt(self, ckpt_path: str, device: str = "cpu"):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state_dict = ckpt["model"] if "model" in ckpt else ckpt
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        self.language_model.load_state_dict(state_dict, strict=True)
        print(f"Loaded pretrained GPT from {ckpt_path}")

    def load_pretrained_siglip(self, model_name: str = "google/siglip-base-patch16-224"):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        weights_path = hf_hub_download(repo_id=model_name, filename="model.safetensors")
        full_sd = load_file(weights_path, device="cpu")
        vision_sd = {
            k: v for k, v in full_sd.items()
            if k.startswith("vision_model.")
            and not k.startswith("vision_model.head.")
            and not k.endswith(".position_ids")
        }
        del full_sd

        missing, unexpected = self.vision_tower.load_state_dict(vision_sd, strict=False)
        assert not missing, (
            f"Missing SigLIP keys ({len(missing)}): {missing[:5]} | "
            f"source sample: {list(vision_sd.keys())[:5]}"
        )
        assert not unexpected, (
            f"Unexpected SigLIP keys ({len(unexpected)}): {unexpected[:5]}"
        )
        print(f"Loaded pretrained SigLIP from {model_name} ({len(vision_sd)} vision tensors)")

    def freeze_for_stage1(self):
        """Stage 1 (Alignment): Train ONLY the projection layer."""
        for p in self.vision_tower.parameters():
            p.requires_grad = False
        for p in self.language_model.parameters():
            p.requires_grad = False
        for p in self.multi_modal_projector.parameters():
            p.requires_grad = True
        print("Stage 1 active: vision_tower & language_model frozen, projector trainable.")

    def unfreeze_for_stage2(self):
        """Stage 2 (Fine-tuning): Keep vision frozen, train projector + GPT."""
        for p in self.vision_tower.parameters():
            p.requires_grad = False
        for p in self.multi_modal_projector.parameters():
            p.requires_grad = True
        for p in self.language_model.parameters():
            p.requires_grad = True
        print("Stage 2 active: vision_tower frozen, projector & language_model trainable.")

    def merge_embeddings(self, image_features, inputs_embeds, input_ids):
        # image_features: [B, 196, 768]
        # inputs_embeds:  [B, seq_len, 768]
        image_mask = (input_ids == self.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        final_embeds = inputs_embeds.clone()
        final_embeds.masked_scatter_(image_mask, image_features.to(inputs_embeds.dtype))
        return final_embeds

    def forward(self, input_ids, pixel_values, labels=None):
        # 1. Text token embeddings
        inputs_embeds = self.language_model.transformer.wte(input_ids)

        # 2. Image patch embeddings -> project to GPT n_embd (768)
        vision_frozen = not any(p.requires_grad for p in self.vision_tower.parameters())
        if vision_frozen:
            with torch.no_grad():
                vision_out = self.vision_tower(pixel_values.to(inputs_embeds.dtype))
        else:
            vision_out = self.vision_tower(pixel_values.to(inputs_embeds.dtype))

        image_features = self.multi_modal_projector(vision_out)

        # 3. Replace <image> placeholder tokens (ID 64001) with image features
        merged_embeds = self.merge_embeddings(image_features, inputs_embeds, input_ids)

        # 4. Run through GPT blocks with learned positional embeddings (wpe)
        B, T, C = merged_embeds.size()
        assert T <= self.language_model.config.block_size, (
            f"Sequence length {T} exceeds block_size {self.language_model.config.block_size}"
        )
        pos = torch.arange(0, T, dtype=torch.long, device=input_ids.device)
        x = merged_embeds + self.language_model.transformer.wpe(pos)
        for block in self.language_model.transformer.h:
            x = block(x)
        x = self.language_model.transformer.ln_f(x)
        logits = self.language_model.lm_head(x)

        loss = None
        if labels is not None:
            # Shift logits/labels for causal LM loss, ignoring -100 (image & prompt tokens)
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss