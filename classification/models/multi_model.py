import torch
import torch.nn as nn
from models.model import get_model
import logging
from conf import cfg

logger = logging.getLogger(__name__)


class MultiModelEnsemble(nn.Module):
    def __init__(self, cfg, num_classes, device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.fusion_type = cfg.MULTI.FUSION_TYPE  # 'logits' or 'cosine'

        self.models = nn.ModuleList()
        self.model_preprocess = None
        self.prev=0

        logger.info(f"--- Initializing Multi-Model Ensemble ({self.fusion_type} fusion) ---")
        for i, arch in enumerate(cfg.MULTI.MODELS):
            logger.info(f"Loading Model {i + 1}/{len(cfg.MULTI.MODELS)}: {arch}")

            temp_cfg = cfg.clone()
            temp_cfg.defrost()
            temp_cfg.MODEL.ARCH = arch
            if  'dinov2' in arch.lower() or 'dino' in arch.lower() :
                temp_cfg.MODEL.USE_CLIP = False
            elif 'clip' in arch.lower():
                temp_cfg.MODEL.USE_CLIP = True

            model, preprocess = get_model(temp_cfg, num_classes, device)
            print(model)

            self.models.append(model)
            if i == 0:
                self.model_preprocess = preprocess

    def forward(self, x, return_features=False):
        final_logits = 0
        count=0

        concat_img_features = []
        concat_text_features = []
        concat_img_pre_features = []
        concat_text_pre_features = []

        concat_logits = []

        for i, model in enumerate(self.models):

            logits, img_f, txt_f, img_pre, txt_pre,logit_scale = model(x, return_features=True)

            final_logits = final_logits + logits

            concat_img_features.append(img_f)
            concat_text_features.append(txt_f)
            concat_img_pre_features.append(img_pre)
            concat_text_pre_features.append(txt_pre)
            concat_logits.append(logits)
            if i==0:
                clip_logit_scale=logit_scale

        count += 1
        final_logits /= count

        output_logits = final_logits



        f_img = torch.cat(concat_img_features, dim=-1)
        f_txt = torch.cat([concat_text_features[0], concat_text_features[0]], dim=-1)
        f_img_pre = torch.cat(concat_img_pre_features, dim=-1)
        f_txt_pre = torch.cat([concat_text_pre_features[0], concat_text_pre_features[0]], dim=-1)

        return output_logits, f_img, f_txt, f_img_pre, f_txt_pre, concat_img_pre_features, concat_text_features, concat_logits, clip_logit_scale



def get_multi_model(cfg, num_classes, device):
    ensemble_model = MultiModelEnsemble(cfg, num_classes, device)
    return ensemble_model, ensemble_model.model_preprocess
