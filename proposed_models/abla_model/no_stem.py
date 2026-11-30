import os

import torch
import torch.nn as nn
from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from einops import rearrange

from utils.model_io import capture_init_args
from proposed_models.functions.stem import ComplexAwareStem
from proposed_models.functions.wt_branch import AdaptiveMultiBandWT_3x3
from compared_models.sca_llm.components.embed import DataEmbedding


class WTLLM_no_stem(nn.Module):

    def __init__(
        self,
        seq_len = 20,
        pred_len = 10,
        feature_size: int = 32,
        gpt2_type: str = "gpt2",
        gpt_layers: int = 6,
        mlp: bool = False,
        embed_size: int = 64,
        conv_dim: int = 128,
        hidden_size: int = 160,
        dropout: float = 0.0,
        num_bridge_heads: int = 8,
        use_wavelet: bool = True,
        in_gpt_dim: int = 256,
    ):
        super().__init__()
        capture_init_args(self, locals())

        if feature_size % 2 != 0:
            raise ValueError(f"feature_size must be even, got {feature_size}")

        self.feature_size = feature_size
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.flat_dim = (feature_size // 2) * embed_size
        self.in_gpt_dim = in_gpt_dim

        self.gpt2, self.gpt_dim = self._load_gpt2(gpt2_type, gpt_layers)
        self._freeze_gpt2(mlp)

        self.stem = ComplexAwareStem(feature_size, embed_size, hidden_size)
        wt_levels = 2
        self.spectral_mixer = AdaptiveMultiBandWT_3x3(seq_len, conv_dim, wt_levels)

        self.history_token_embed = nn.Conv1d(
            in_channels=self.feature_size,
            out_channels=self.in_gpt_dim,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
        )
        self.history_dropout = nn.Dropout(dropout)
        self.history_norm = nn.LayerNorm(self.in_gpt_dim)

        self.gpt_input_dim_up = DataEmbedding(self.in_gpt_dim, self.gpt_dim, dropout)
        
        self.output_norm = nn.LayerNorm(self.gpt_dim)
        self.output_head = nn.Sequential(
            nn.Linear(self.gpt_dim, self.gpt_dim),
            nn.GELU(),
            nn.Linear(self.gpt_dim, feature_size),
        )

    def _resolve_model_path(self, gpt2_type: str) -> str:
        local_root = os.environ.get("WT_LLM_GPT2_DIR")
        if local_root:
            candidates = [local_root, os.path.join(local_root, gpt2_type)]
            for candidate in candidates:
                if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, "config.json")):
                    return candidate
        return gpt2_type if "gpt2" in gpt2_type else "gpt2"

    def _load_gpt2(self, gpt2_type: str, gpt_layers: int):
        model_path = self._resolve_model_path(gpt2_type)
        local_only = os.path.isdir(model_path)

        if gpt2_type == "gpt2-medium":
            gpt_dim = 1024
        elif gpt2_type == "gpt2-large":
            gpt_dim = 1280
        elif gpt2_type == "gpt2-xl":
            gpt_dim = 1600
        else:
            gpt_dim = 768

        model = GPT2Model.from_pretrained(
            model_path,
            local_files_only=local_only,
            output_attentions=False,
            output_hidden_states=False,
            attn_implementation="eager",
        )
        model.h = model.h[:gpt_layers]
        return model, gpt_dim

    def _freeze_gpt2(self, mlp: bool):
        for name, param in self.gpt2.named_parameters():
            if "ln" in name or "wpe" in name:
                param.requires_grad = True
            elif mlp and "mlp" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    def _encode_history(self, x_enc: torch.Tensor) -> torch.Tensor:
        batch_size = x_enc.size(0)

        x_feat = rearrange(x_enc, 'b l (k o) -> b l k o', o=2)
        x_feat = self.spectral_mixer(x_feat)
        x_flat = x_feat.reshape(batch_size, self.seq_len, self.feature_size)

        history_tokens = self.history_token_embed(x_flat.transpose(1, 2)).transpose(1, 2)
        history_tokens = self.history_norm(self.history_dropout(history_tokens))
        return history_tokens

    def forward(self, x_enc: torch.Tensor) -> torch.Tensor:
        mean = torch.mean(x_enc)
        std = torch.std(x_enc)
        x_enc = (x_enc - mean) / (std + 1e-6)

        history_tokens = self._encode_history(x_enc)
        gpt_input_up = self.gpt_input_dim_up(history_tokens)
        gpt_output = self.gpt2(inputs_embeds=gpt_input_up).last_hidden_state

        future_hidden = gpt_output[:, -self.pred_len :, :]

        decoded = self.output_norm(future_hidden)
        x_out = self.output_head(decoded)

        return x_out * (std + 1e-6) + mean