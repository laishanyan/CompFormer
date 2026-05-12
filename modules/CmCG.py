import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class CrossModalCompensationGenerator(nn.Module):
    """
    Cross-modal Compensation Generator (Module 2) for CompFormer.

    Inputs:
      Z_t: (B, Lt, D)  textual tokens, e.g., (B,32,768)
      Z_v: (B, Lv, D)  visual tokens,  e.g., (B,196,768)
      g_t_from_v: (B, D) gate for injecting visual compensation into text
      g_v_from_t: (B, D) gate for injecting text compensation into vision
      attn_mask_t: (B, Lt) optional attention mask for text (1=valid, 0=pad)

    Outputs:
      h_t_tilde: (B, D) compensated textual global representation
      h_v_tilde: (B, D) compensated visual global representation
      c_t_from_v: (B, D) compensation vector (t <- v)
      c_v_from_t: (B, D) compensation vector (v <- t)
    """

    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 8,
        dropout: float = 0.1,
        text_pool: str = "cls",      # "cls" or "mean"
        vision_pool: str = "mean",   # "mean" or "attn"
        comp_pool: str = "mean",     # pooling for compensation tokens: "cls" or "mean"
        use_layernorm: bool = True,
        learnable_scale: bool = True,
        scale_init: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert text_pool in ("cls", "mean")
        assert vision_pool in ("mean", "attn")
        assert comp_pool in ("cls", "mean")

        self.dim = dim
        self.text_pool = text_pool
        self.vision_pool = vision_pool
        self.comp_pool = comp_pool
        self.eps = eps

        # Directional cross-attention modules
        # t <- v : Q=Z_t, K=Z_v, V=Z_v
        self.attn_t_from_v = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        # v <- t : Q=Z_v, K=Z_t, V=Z_t
        self.attn_v_from_t = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        self.ln_t = nn.LayerNorm(dim) if use_layernorm else nn.Identity()
        self.ln_v = nn.LayerNorm(dim) if use_layernorm else nn.Identity()
        self.ln_ct = nn.LayerNorm(dim) if use_layernorm else nn.Identity()
        self.ln_cv = nn.LayerNorm(dim) if use_layernorm else nn.Identity()

        # Optional attention pooling for vision global token (if you want, consistent with earlier wrapper idea)
        if vision_pool == "attn":
            self.v_query = nn.Parameter(torch.randn(dim) * 0.02)
            self.v_q = nn.Linear(dim, dim)
            self.v_k = nn.Linear(dim, dim)
            self.v_v = nn.Linear(dim, dim)

        # scaling factor for injected compensation (helps training stability)
        if learnable_scale:
            self._scale_raw = nn.Parameter(torch.tensor(float(scale_init)))
        else:
            self.register_buffer("_scale_raw", torch.tensor(float(scale_init)), persistent=False)
        self.learnable_scale = learnable_scale

    def _scale_pos(self) -> torch.Tensor:
        # non-negative scale
        return F.softplus(self._scale_raw)

    def _pool_text(self, Z_t: torch.Tensor, attn_mask_t: Optional[torch.Tensor]) -> torch.Tensor:
        if self.text_pool == "cls":
            return Z_t[:, 0, :]
        if attn_mask_t is None:
            return Z_t.mean(dim=1)
        w = attn_mask_t.float()
        return (Z_t * w.unsqueeze(-1)).sum(dim=1) / (w.sum(dim=1, keepdim=True) + self.eps)

    def _pool_vision(self, Z_v: torch.Tensor) -> torch.Tensor:
        if self.vision_pool == "mean":
            return Z_v.mean(dim=1)
        # attention pooling
        B, Lv, D = Z_v.shape
        q = self.v_q(self.v_query).view(1, 1, D).expand(B, 1, D)  # (B,1,D)
        k = self.v_k(Z_v)                                         # (B,Lv,D)
        v = self.v_v(Z_v)                                         # (B,Lv,D)
        attn_logits = torch.matmul(q, k.transpose(1, 2)) / (D ** 0.5)  # (B,1,Lv)
        attn = F.softmax(attn_logits, dim=-1)
        pooled = torch.matmul(attn, v).squeeze(1)                 # (B,D)
        return pooled

    def _pool_comp(self, C: torch.Tensor, attn_mask_t: Optional[torch.Tensor], is_text_like: bool) -> torch.Tensor:
        """
        Pool compensation tokens to (B,D).
        For t<-v: C has shape (B,Lt,D), can use CLS or mean (masked).
        For v<-t: C has shape (B,Lv,D), usually mean.
        """
        if self.comp_pool == "cls" and is_text_like:
            return C[:, 0, :]
        # mean pooling (masked for text-like)
        if is_text_like and attn_mask_t is not None:
            w = attn_mask_t.float()
            return (C * w.unsqueeze(-1)).sum(dim=1) / (w.sum(dim=1, keepdim=True) + self.eps)
        return C.mean(dim=1)

    def forward(
        self,
        Z_t: torch.Tensor,
        Z_v: torch.Tensor,
        g_t_from_v: torch.Tensor,
        g_v_from_t: torch.Tensor,
        attn_mask_t: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """
        Z_t: (B,Lt,D), Z_v: (B,Lv,D)
        g_t_from_v, g_v_from_t: (B,D)
        attn_mask_t: (B,Lt) with 1=valid, 0=pad (optional)
        """
        assert Z_t.dim() == 3 and Z_v.dim() == 3, "Z_t and Z_v must be (B,L,D)"
        B, Lt, D = Z_t.shape
        B2, Lv, D2 = Z_v.shape
        assert B == B2 and D == D2 == self.dim, "Batch or dim mismatch"
        assert g_t_from_v.shape == (B, D) and g_v_from_t.shape == (B, D), "Gate shape must be (B,D)"

        # 1) Global representations (consistent interface for downstream)
        h_t = self._pool_text(Z_t, attn_mask_t)   # (B,D)
        h_v = self._pool_vision(Z_v)              # (B,D)
        h_t = self.ln_t(h_t)
        h_v = self.ln_v(h_v)

        # 2) Directional cross-attention to extract compensation tokens
        # PyTorch MHA expects key_padding_mask True for PAD positions
        key_padding_mask_t = None
        if attn_mask_t is not None:
            key_padding_mask_t = (attn_mask_t == 0)  # True => ignore

        # t <- v : query=text tokens, key/value=vision tokens
        C_t_from_v, A_t_from_v = self.attn_t_from_v(
            query=Z_t, key=Z_v, value=Z_v,
            key_padding_mask=None,     # no padding for vision patches
            need_weights=True,
            average_attn_weights=False # keep heads if you want analysis
        )  # C: (B,Lt,D), A: (B,heads,Lt,Lv)

        # v <- t : query=vision tokens, key/value=text tokens
        C_v_from_t, A_v_from_t = self.attn_v_from_t(
            query=Z_v, key=Z_t, value=Z_t,
            key_padding_mask=key_padding_mask_t,
            need_weights=True,
            average_attn_weights=False
        )  # C: (B,Lv,D), A: (B,heads,Lv,Lt)

        # 3) Pool compensation tokens -> compensation vectors
        c_t_from_v = self._pool_comp(C_t_from_v, attn_mask_t, is_text_like=True)   # (B,D)
        c_v_from_t = self._pool_comp(C_v_from_t, None,       is_text_like=False)  # (B,D)

        c_t_from_v = self.ln_ct(c_t_from_v)
        c_v_from_t = self.ln_cv(c_v_from_t)

        # 4) Feature-wise gated injection (directional)
        s = self._scale_pos()  # scalar >= 0
        h_t_tilde = h_t + s * (g_t_from_v * c_t_from_v)
        h_v_tilde = h_v + s * (g_v_from_t * c_v_from_t)

        if not return_aux:
            return h_t_tilde, h_v_tilde, c_t_from_v, c_v_from_t

        aux: Dict[str, torch.Tensor] = {
            "h_t": h_t, "h_v": h_v,
            "C_t_from_v": C_t_from_v, "C_v_from_t": C_v_from_t,
            "A_t_from_v": A_t_from_v, "A_v_from_t": A_v_from_t,
            "scale": s.detach(),
            "mean_gate_t_from_v": g_t_from_v.mean(dim=-1, keepdim=True),
            "mean_gate_v_from_t": g_v_from_t.mean(dim=-1, keepdim=True),
        }
        return h_t_tilde, h_v_tilde, c_t_from_v, c_v_from_t, aux
