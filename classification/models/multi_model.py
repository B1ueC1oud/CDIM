import logging

import torch.nn as nn

from models.model import get_model

logger = logging.getLogger(__name__)


class MultiModelEnsemble(nn.Module):
    # models[0]: CLIP, models[1]: frozen DINOv2
    def __init__(self, cfg, num_classes, device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.models = nn.ModuleList()
        self.model_preprocess = None

        for i, arch in enumerate(cfg.MULTI.MODELS):
            logger.info(f"Loading model {i + 1}/{len(cfg.MULTI.MODELS)}: {arch}")
            temp_cfg = cfg.clone()
            temp_cfg.defrost()
            temp_cfg.MODEL.ARCH = arch
            if "dino" in arch.lower():
                temp_cfg.MODEL.USE_CLIP = False
            model, preprocess = get_model(temp_cfg, num_classes, device)
            self.models.append(model)
            if i == 0:
                self.model_preprocess = preprocess

    def forward(self, x, return_features=False):
        outs = [model(x, return_features=True) for model in self.models]
        logits, img_f, txt_f, img_pre, txt_pre = outs[0][:5]  # CLIP outputs
        if not return_features:
            return logits
        return (logits, img_f, txt_f, img_pre, txt_pre,
                [o[3] for o in outs],  # pre-norm image features per model
                [o[2] for o in outs],  # text features per model
                [o[0] for o in outs])  # logits per model


def get_multi_model(cfg, num_classes, device):
    ensemble_model = MultiModelEnsemble(cfg, num_classes, device)
    return ensemble_model, ensemble_model.model_preprocess