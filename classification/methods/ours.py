import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from methods.base import TTAMethod
from utils.registry import ADAPTATION_REGISTRY


def zero_shot_dino_ensemble(feat_clip, feat_dino, text_features, logitscale=None):
    with torch.no_grad():
        C = feat_clip.detach()
        C = C / C.norm(dim=1, keepdim=True)
        D = feat_dino.detach()
        D = D / D.norm(dim=1, keepdim=True)
        Tex = text_features.detach()
        Tex = Tex / Tex.norm(dim=1, keepdim=True)

        M = torch.mm(C.t(), D) / C.size(0)
        T_DINO = M.T @ Tex.T
        T_DINO = T_DINO / T_DINO.norm(dim=0, keepdim=True)
        logits_dino = (D @ T_DINO) * logitscale

    return logits_dino.detach()

class OnlineLogitAdjustment(nn.Module):

    def __init__(self, num_classes=1000, alpha=0.9):
        super().__init__()
        self.alpha = alpha

        # init(\bar{\pi}_c^{(0)} = 1/K, UNIFORM)
        self.register_buffer('ema_target_prior', torch.ones(num_classes) / num_classes)

    def adjust_logits(self, logits, device):
        self.ema_target_prior = self.ema_target_prior.to(device)
        probs = F.softmax(logits, dim=1)

        # 1.  (\hat{\pi}_c^{(t)})
        batch_prior = probs.mean(dim=0)

        # 2. EMA (\bar{\pi}_c^{(t)} = \alpha * \bar{\pi}_c^{(t-1)} + (1-\alpha) * \hat{\pi}_c^{(t)})
        self.ema_target_prior = self.alpha * self.ema_target_prior + (1 - self.alpha) * batch_prior

        # 3. Logit Adjustment (z_adj = z_ens - \log \bar{\pi}_c^{(t)})
        adjustment_term = torch.log(self.ema_target_prior + 1e-8)
        adjusted_logits = logits - adjustment_term.unsqueeze(0)

        return adjusted_logits


def adaptive_confidence_gate(logits, discard_ratio=0.1):

    uncertainty_scores = -torch.logsumexp(logits, dim=1)

    k = max(1, int(len(uncertainty_scores) * discard_ratio))
    adaptive_threshold = torch.topk(uncertainty_scores, k)[0][-1]

    reliable_mask = (uncertainty_scores < adaptive_threshold).float()

    return reliable_mask

@ADAPTATION_REGISTRY.register()
class OURS(TTAMethod):
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)
        self.use_scaler = True
        self.scaler = torch.cuda.amp.GradScaler(init_scale=1000) if self.use_scaler else None
        self.num_classes = num_classes

        self.label_adapter = OnlineLogitAdjustment(num_classes=self.num_classes)

    def configure_model(self):
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        for nm, m in self.model.named_modules():
            if "models.0" in nm:
                if isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)):
                    m.train()
                    for param in m.parameters():
                        param.requires_grad = True
                elif isinstance(m, nn.BatchNorm2d):
                    m.train()
                    for param in m.parameters():
                        param.requires_grad = True
                    m.track_running_stats = False
                    m.running_mean = None
                    m.running_var = None

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        imgs_test = x[0]

        if self.use_scaler:
            with torch.cuda.amp.autocast():
                outputs = self.model(imgs_test, return_features=True)
        else:
            outputs = self.model(imgs_test, return_features=True)

        logits, img_features, text_features, img_pre_features, text_pre_features, model_img_pre_list, model_txt_list, model_logits_list, clip_logit_scale = outputs
        loss = 0
        feat_clip = model_img_pre_list[0].float()
        feat_dino = model_img_pre_list[1].float()
        logits_clip_raw = model_logits_list[0].float()

        new_dino_logit_safe = zero_shot_dino_ensemble(feat_clip, feat_dino, model_txt_list[0], 20.0)
        ensemble_logits = (0.5 * logits_clip_raw) + (0.5 * new_dino_logit_safe)

        id_mask = adaptive_confidence_gate(ensemble_logits, discard_ratio=0.05)

        p_fused = F.softmax(ensemble_logits, dim=1)
        sample_entropy = -torch.sum(p_fused * torch.log(p_fused + 1e-8), dim=1)
        valid_count = id_mask.sum() + 1e-8
        masked_ent_cond = (sample_entropy * id_mask).sum() / valid_count
        p_mean = p_fused.mean(dim=0)
        ent_marg = torch.sum(p_mean * torch.log(p_mean + 1e-8))

        loss_fused_ts_im_masked = masked_ent_cond + ent_marg

        total_loss = (1.0 * loss_fused_ts_im_masked)
        loss += total_loss

        final_adjusted_logits = self.label_adapter.adjust_logits(ensemble_logits, device=ensemble_logits.device)

        self.optimizer.zero_grad()
        if self.use_scaler:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()

        return final_adjusted_logits.detach()

    def collect_params(self):
        params = []
        names = []
        for nm, p in self.model.named_parameters():
            if p.requires_grad:
                params.append(p)
                names.append(nm)
        return params, names