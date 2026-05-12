import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Dict


@dataclass
class LossWeights:
    lambda_red: float = 0.1
class CompFormerLoss(nn.Module):
    """
    Loss for CompFormer (TPAMI-oriented):
      L = L_cls + λ1 L_aux + λ2 L_red + λ3 L_gate + λ4 L_cons

    Expected inputs:
      logits:      (B,C) fused prediction logits
      y:           (B,)  ground-truth class indices (long)

      logits_t:    (B,C) optional, prediction from h_t_tilde
      logits_v:    (B,C) optional, prediction from h_v_tilde

      h_t_tilde:   (B,D) optional, compensated text repr
      h_v_tilde:   (B,D) optional, compensated vision repr
      c_t_from_v:  (B,D) optional, compensation vector t<-v
      c_v_from_t:  (B,D) optional, compensation vector v<-t

      g_t_from_v:  (B,D) optional gate
      g_v_from_t:  (B,D) optional gate

      logits_aug:  (B,C) optional (e.g., another view prediction) for consistency
    """

    def __init__(
        self,
        weights: LossWeights = LossWeights(),
        class_weights: Optional[torch.Tensor] = None,  # (C,) if needed
        use_relu_cos: bool = True,  # ReLU(cos) to be conservative
        eps: float = 1e-6,
    ):
        super().__init__()
        self.w = weights
        self.use_relu_cos = use_relu_cos
        self.eps = eps
        self.register_buffer("class_weights", class_weights if class_weights is not None else None, persistent=False)

    def _ce(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, y, weight=self.class_weights)

    def _cos_sim(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # cosine similarity per-sample: (B,)
        a = a / (a.norm(dim=-1, keepdim=True) + self.eps)
        b = b / (b.norm(dim=-1, keepdim=True) + self.eps)
        return (a * b).sum(dim=-1)

    def forward(self,h_t_tilde,
        h_v_tilde,
        c_t_from_v,
        c_v_from_t,
    ) -> Dict[str, torch.Tensor]:


        # L_red = torch.zeros((), device=logits.device)
        L_red = torch.zeros(())
        if (h_t_tilde is not None) and (c_t_from_v is not None):
            cos_tv = self._cos_sim(h_t_tilde, c_t_from_v)  # (B,)
            if self.use_relu_cos:
                cos_tv = F.relu(cos_tv)
            L_red = L_red + cos_tv.mean()

        if (h_v_tilde is not None) and (c_v_from_t is not None):
            cos_vt = self._cos_sim(h_v_tilde, c_v_from_t)  # (B,)
            if self.use_relu_cos:
                cos_vt = F.relu(cos_vt)
            L_red = L_red + cos_vt.mean()

        return L_red