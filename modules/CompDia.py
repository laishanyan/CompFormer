import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class ComplementarityDiagnoser(nn.Module):
    """
    Inputs:
      Z_t: (B, Lt, D)  e.g., (B,32,768)
      Z_v: (B, Lv, D)  e.g., (B,196,768)
    Outputs:
      g_t_from_v, g_v_from_t: (B,D) in [0,1]
    """

    def __init__(
        self,
        dim: int = 768,
        hidden: int = 512,
        dropout: float = 0.1,
        text_pool: str = "cls",   # "cls" or "mean"
        vision_pool: str = "mean",# "mean" or "attn"
        gate_bias_init: float = -2.0,
        use_layernorm: bool = True,
    ):
        super().__init__()
        assert text_pool in ("cls", "mean")
        assert vision_pool in ("mean", "attn")
        self.dim = dim
        self.text_pool = text_pool
        self.vision_pool = vision_pool

        self.ln_t = nn.LayerNorm(dim) if use_layernorm else nn.Identity()
        self.ln_v = nn.LayerNorm(dim) if use_layernorm else nn.Identity()

        # optional attention pooling for vision
        if vision_pool == "attn":
            self.v_query = nn.Parameter(torch.randn(dim) * 0.02)
            self.v_q = nn.Linear(dim, dim)
            self.v_k = nn.Linear(dim, dim)
            self.v_v = nn.Linear(dim, dim)

        in_dim = 3 * dim

        def build_mlp():
            mlp = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim),
            )
            nn.init.constant_(mlp[-1].bias, gate_bias_init)
            return mlp

        self.mlp_t_from_v = build_mlp()
        self.mlp_v_from_t = build_mlp()

    def _pool_text(self, Z_t: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        # Z_t: (B,Lt,D)
        if self.text_pool == "cls":
            return Z_t[:, 0, :]
        # mean with mask (recommended if padding exists)
        if attn_mask is None:
            return Z_t.mean(dim=1)
        w = attn_mask.float()
        return (Z_t * w.unsqueeze(-1)).sum(dim=1) / (w.sum(dim=1, keepdim=True) + 1e-6)

    def _pool_vision(self, Z_v: torch.Tensor) -> torch.Tensor:
        # Z_v: (B,Lv,D)
        if self.vision_pool == "mean":
            return Z_v.mean(dim=1)
        # attention pooling
        B, Lv, D = Z_v.shape
        q = self.v_q(self.v_query).view(1, 1, D).expand(B, 1, D)
        k = self.v_k(Z_v)
        v = self.v_v(Z_v)
        attn_logits = torch.matmul(q, k.transpose(1, 2)) / (D ** 0.5)  # (B,1,Lv)
        attn = F.softmax(attn_logits, dim=-1)
        pooled = torch.matmul(attn, v).squeeze(1)  # (B,D)
        return pooled

    def forward(
        self,
        Z_t: torch.Tensor,
        Z_v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        assert Z_t.dim() == 3 and Z_v.dim() == 3
        assert Z_t.size(-1) == self.dim and Z_v.size(-1) == self.dim

        h_t = self._pool_text(Z_t, attn_mask)  # (B,D)
        h_v = self._pool_vision(Z_v)           # (B,D)

        ht = self.ln_t(h_t)
        hv = self.ln_v(h_v)

        u_t_from_v = torch.cat([ht, hv, ht - hv], dim=-1)  # (B,3D)
        u_v_from_t = torch.cat([hv, ht, hv - ht], dim=-1)  # (B,3D)

        g_t_from_v = torch.sigmoid(self.mlp_t_from_v(u_t_from_v))  # (B,D)
        g_v_from_t = torch.sigmoid(self.mlp_v_from_t(u_v_from_t))  # (B,D)

        if not return_aux:
            return g_t_from_v, g_v_from_t

        aux: Dict[str, torch.Tensor] = {
            "h_t": h_t, "h_v": h_v,
            "mean_gate_t_from_v": g_t_from_v.mean(dim=-1, keepdim=True),
            "mean_gate_v_from_t": g_v_from_t.mean(dim=-1, keepdim=True),
        }
        return g_t_from_v, g_v_from_t, aux
