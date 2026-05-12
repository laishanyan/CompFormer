import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class ComplementarityPreservingFusionHead(nn.Module):
    """
    Module 3: Complementarity-Preserving Fusion Head

    Inputs:
      h_t_tilde: (B, D) compensated text representation
      h_v_tilde: (B, D) compensated vision representation

    Output:
      h_f: (B, D) fused representation

    Core:
      u_f = [h_t_tilde || h_v_tilde || (h_t_tilde - h_v_tilde)]  -> MLP -> h_f
    """

    def __init__(
        self,
        dim: int = 768,
        hidden: int = 512,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.use_residual = use_residual

        in_dim = 3 * dim

        self.ln_in = nn.LayerNorm(in_dim) if use_layernorm else nn.Identity()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.ln_out = nn.LayerNorm(dim) if use_layernorm else nn.Identity()
        self.ln = nn.LayerNorm(768)

    def forward(self, h_t_tilde: torch.Tensor, h_v_tilde: torch.Tensor, return_aux: bool = False):
        assert h_t_tilde.dim() == 2 and h_v_tilde.dim() == 2, "Inputs must be (B,D)"
        B, D = h_t_tilde.shape
        assert h_v_tilde.shape == (B, D), f"h_v_tilde must be (B,{D})"
        assert D == self.dim, f"Expected dim={self.dim}, got {D}"

        # u_f = [t || v || (t - v)]
        diff = h_t_tilde - h_v_tilde
        u_f = torch.cat([h_t_tilde, h_v_tilde, diff], dim=-1)  # (B,3D)
        u_f_n = self.ln_in(u_f)

        h = self.mlp(u_f_n)  # (B,D)

        if self.use_residual:
            # residual anchor to prevent over-smoothing / collapse
            h = h + 0.5 * (h_t_tilde + h_v_tilde)

        h_f = self.ln_out(h)

        if not return_aux:
            return h_f

        aux: Dict[str, torch.Tensor] = {
            "u_f": u_f,
            "diff": diff,
            "mean_abs_diff": diff.abs().mean(dim=-1, keepdim=True),  # (B,1)
        }
        return h_f
