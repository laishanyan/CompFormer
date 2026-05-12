import torch.nn.functional as F
import torch
import torch.nn as nn
from .ViT import ViT
from .BERT import Bert
from .CompDia import ComplementarityDiagnoser
from .CmCG import CrossModalCompensationGenerator
from .CMPFusion import ComplementarityPreservingFusionHead
from .ViTrans import PretrainedViT
from .Loss import CompFormerLoss

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Model(nn.Module):
    def __init__(self, config):
        super(Model, self).__init__()
        self.fc1 = nn.Linear(config.dim_model, config.num_classes)
        self.vit = ViT(config)
        self.dropout = nn.Dropout(config.dropout)
        self.ln = nn.LayerNorm(config.dim_model)
        self.bert = Bert(config)
        self.compdia = ComplementarityDiagnoser(dim=config.dim_model, hidden=512, dropout=0.2)
        self.cmcg = CrossModalCompensationGenerator(dim=config.dim_model, num_heads=8, dropout=0.2, text_pool="cls", vision_pool="mean")
        self.cmpfusion = ComplementarityPreservingFusionHead(dim=config.dim_model, hidden=512, dropout=0.2)
        self.vitrans = PretrainedViT(model_path=config.vit_path)
        self.cfloss = CompFormerLoss()
        self.fc2 = nn.Linear(config.dim_model, config.num_classes)

    def vit_encoder(self, x):
        features = self.vitrans(x)
        cls = features['cls_token']
        img = features['img_token']
        return img, cls.squeeze(1)


    def forward(self, x):
        img = x[0]
        context = x[1]  # 输入的句子
        mask = x[3]  # 对padding部分进行mask，和句子一个size，padding部分用0表示，如：[1, 1, 1, 1, 0, 0]
        text, text_cls = self.bert(context, mask)
        img, img_cls = self.vit_encoder(img)
        g_t_from_v, g_v_from_t = self.compdia(text, img)
        h_t_tilde, h_v_tilde, c_t_from_v, c_v_from_t = self.cmcg(text, img, g_t_from_v, g_v_from_t)
        l_red = self.cfloss(h_t_tilde, h_v_tilde, c_t_from_v, c_v_from_t)
        h_f = self.cmpfusion(h_t_tilde, h_v_tilde)
        fc_h_t = self.fc2(h_t_tilde)
        fc_h_v = self.fc2(h_v_tilde)
        out = self.ln(h_f)
        out = self.fc1(out)
        return out, fc_h_t, fc_h_v, l_red