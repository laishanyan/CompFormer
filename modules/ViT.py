"""
视觉Transformer模型，用于提取视觉特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from einops import rearrange


class ViT(nn.Module):
    def __init__(self, config):
        super(ViT, self).__init__()
        self.patch_embed = PatchEmbed()
        self.postion_embedding = Positional_Encoding(config.embed, config.img_pad_size, config.dropout, config.device)
        self.encoder = Encoder(config.dim_model, config.num_head, config.dim_model, config.dropout)
        self.encoders = nn.ModuleList([
            copy.deepcopy(self.encoder)
            for _ in range(config.num_encoder)])
        self.dropout = nn.Dropout(config.dropout)
        self.fc1 = nn.Linear(config.pad_size * config.dim_model, config.num_classes)
        self.query = nn.Parameter(torch.randn(config.dim_model) * 0.02)  # (D,)
        self.q_proj = nn.Linear(config.dim_model, config.dim_model)
        self.k_proj = nn.Linear(config.dim_model, config.dim_model)
        self.v_proj = nn.Linear(config.dim_model, config.dim_model)
        self.out = nn.Sequential(
            nn.Linear(config.dim_model, config.dim_model),
            # nn.GELU(),
            nn.Dropout(0.2),
            # nn.Linear(256, config.dim_model),
        )

        self.ln = nn.LayerNorm(config.dim_model)

    def build_cls(self,img_token):
        B, N, D = img_token.shape
        q = self.q_proj(self.query).view(1, 1, D).expand(B, 1, D)  # (B,1,D)
        k = self.k_proj(img_token)  # (B,N,D)
        v = self.v_proj(img_token)  # (B,N,D)

        # scaled dot-product attention over tokens
        attn_logits = torch.einsum("bqd,bnd->bqn", q, k) / (D ** 0.5)
        attn = F.softmax(attn_logits, dim=-1)  # (B,1,N)
        pooled = torch.einsum("bqn,bnd->bqd", attn, v).squeeze(1)  # (B,D)

        cls_token = self.out(pooled)
        return cls_token

    def forward(self, x):
        out = self.patch_embed(x)
        out = self.postion_embedding(out)
        for encoder in self.encoders:
            out = encoder(out)
        out = self.dropout(out)
        cls_token = self.build_cls(out)
        return out, cls_token

class PatchEmbed(nn.Module):
    def __init__(self, image_size= 224, patch_size=16, embed_dim=768):
        super(PatchEmbed, self).__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = (image_size // patch_size, image_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        # 使用ResNet的预训练权重初始化嵌入层，这里只是为了演示如何嵌入patches，实际应用中可以直接使用线性层
        self.conv = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # 使用卷积层将图像分割成patches并嵌入
        x = self.conv(x)
        # 展平patches以适应后续的全连接层或Transformer层
        x = rearrange(x, 'b c h w -> b (h w) c', h=self.grid_size[0], w=self.grid_size[1])
        return x


class Encoder(nn.Module):
    def __init__(self, dim_model, num_head, hidden, dropout):
        super(Encoder, self).__init__()
        self.attention = Multi_Head_Attention(dim_model, num_head, dropout)
        self.feed_forward = Position_wise_Feed_Forward(dim_model, hidden, dropout)

    def forward(self, x):
        out = self.attention(x)
        out = self.feed_forward(out)
        return out


class Positional_Encoding(nn.Module):
    def __init__(self, embed, pad_size, dropout, device):
        super(Positional_Encoding, self).__init__()
        self.device = device
        self.pe = torch.tensor([[pos / (10000.0 ** (i // 2 * 2.0 / embed)) for i in range(embed)] for pos in range(pad_size)])
        self.pe[:, 0::2] = np.sin(self.pe[:, 0::2])
        self.pe[:, 1::2] = np.cos(self.pe[:, 1::2])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = x + nn.Parameter(self.pe, requires_grad=False).to(self.device)
        out = self.dropout(out)
        return out


class Scaled_Dot_Product_Attention(nn.Module):
    '''Scaled Dot-Product Attention '''
    def __init__(self):
        super(Scaled_Dot_Product_Attention, self).__init__()

    def forward(self, Q, K, V, scale=None):
        '''
        Args:
            Q: [batch_size, len_Q, dim_Q]
            K: [batch_size, len_K, dim_K]
            V: [batch_size, len_V, dim_V]
            scale: 缩放因子 论文为根号dim_K
        Return:
            self-attention后的张量，以及attention张量
        '''
        attention = torch.matmul(Q, K.permute(0, 2, 1))
        if scale:
            attention = attention * scale
        # if mask:  # TODO change this
        #     attention = attention.masked_fill_(mask == 0, -1e9)
        attention = F.softmax(attention, dim=-1)
        context = torch.matmul(attention, V)
        return context


class Multi_Head_Attention(nn.Module):
    def __init__(self, dim_model, num_head, dropout=0.0):
        super(Multi_Head_Attention, self).__init__()
        self.num_head = num_head
        assert dim_model % num_head == 0
        self.dim_head = dim_model // self.num_head
        self.fc_Q = nn.Linear(dim_model, num_head * self.dim_head)
        self.fc_K = nn.Linear(dim_model, num_head * self.dim_head)
        self.fc_V = nn.Linear(dim_model, num_head * self.dim_head)
        self.attention = Scaled_Dot_Product_Attention()
        self.fc = nn.Linear(num_head * self.dim_head, dim_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim_model)

    def forward(self, x):
        batch_size = x.size(0)
        Q = self.fc_Q(x)
        K = self.fc_K(x)
        V = self.fc_V(x)
        Q = Q.view(batch_size * self.num_head, -1, self.dim_head)
        K = K.view(batch_size * self.num_head, -1, self.dim_head)
        V = V.view(batch_size * self.num_head, -1, self.dim_head)
        # if mask:  # TODO
        #     mask = mask.repeat(self.num_head, 1, 1)  # TODO change this
        scale = K.size(-1) ** -0.5  # 缩放因子
        context = self.attention(Q, K, V, scale)

        context = context.view(batch_size, -1, self.dim_head * self.num_head)
        out = self.fc(context)
        out = self.dropout(out)
        out = out + x  # 残差连接
        out = self.layer_norm(out)
        return out


class Position_wise_Feed_Forward(nn.Module):
    def __init__(self, dim_model, hidden, dropout=0.0):
        super(Position_wise_Feed_Forward, self).__init__()
        self.fc1 = nn.Linear(dim_model, hidden)
        self.fc2 = nn.Linear(hidden, dim_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim_model)

    def forward(self, x):
        out = self.fc1(x)
        out = F.relu(out)
        out = self.fc2(out)
        out = self.dropout(out)
        out = out + x  # 残差连接
        out = self.layer_norm(out)
        return out


