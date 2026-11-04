import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.base import TTAMethod
from utils.registry import ADAPTATION_REGISTRY


@torch.no_grad()
def dino_logits(feat_clip, feat_dino, text_feat, tau_inv):
    # Eq. (1)-(2): cross-covariance text prototypes and DINO logits
    C = F.normalize(feat_clip, dim=1)
    D = F.normalize(feat_dino, dim=1)
    T = F.normalize(text_feat.detach(), dim=1)
    M = C.t() @ D / C.size(0)
    T_dino = F.normalize(M.t() @ T.t(), dim=0)
    return tau_inv * (D @ T_dino)


def confidence_gate(logits, rho):
    # Eq. (4)-(5): drop the k = max(1, floor(rho * B)) largest E_i
    E = -torch.logsumexp(logits, dim=1)
    k = max(1, int(E.size(0) * rho))
    thr = torch.topk(E, k)[0][-1]
    return (E < thr).float()


class OnlineLogitAdjustment(nn.Module):
    # Eq. (8)-(9)
    def __init__(self, num_classes, alpha):
        super().__init__()
        self.alpha = alpha
        self.register_buffer("prior", torch.ones(num_classes) / num_classes)

    @torch.no_grad()
    def forward(self, logits):
        self.prior = self.prior.to(logits.device)
        batch_prior = F.softmax(logits, dim=1).mean(dim=0)
        self.prior = self.alpha * self.prior + (1 - self.alpha) * batch_prior
        return logits - torch.log(self.prior + 1e-8).unsqueeze(0)


@ADAPTATION_REGISTRY.register()
class OURS(TTAMethod):
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)
        self.scaler = torch.cuda.amp.GradScaler(init_scale=1000)
        self.tau_inv = cfg.CDIM.TAU_D_INV
        self.rho = cfg.CDIM.RHO
        self.ola = OnlineLogitAdjustment(num_classes, cfg.CDIM.ALPHA)

    def configure_model(self):
        # norm-layer affine parameters of CLIP (models.0) are trainable
        self.model.eval()
        self.model.requires_grad_(False)
        for nm, m in self.model.named_modules():
            if "models.0" not in nm:
                continue
            if isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)):
                m.train()
                m.requires_grad_(True)
            elif isinstance(m, nn.BatchNorm2d):
                m.train()
                m.requires_grad_(True)
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None

    def collect_params(self):
        params, names = [], []
        for nm, p in self.model.named_parameters():
            if p.requires_grad:
                params.append(p)
                names.append(nm)
        return params, names

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        with torch.cuda.amp.autocast():
            outputs = self.model(x[0], return_features=True)
        _, _, _, _, _, img_pre_list, txt_list, logits_list = outputs
        feat_clip, feat_dino = img_pre_list[0].float(), img_pre_list[1].float()

        # Eq. (2)-(3): logit ensemble
        z_clip = logits_list[0].float()
        z_dino = dino_logits(feat_clip, feat_dino, txt_list[0], self.tau_inv)
        z_ens = 0.5 * (z_clip + z_dino)

        # Eq. (4)-(6): gated information maximization
        gate = confidence_gate(z_ens, self.rho)
        p = F.softmax(z_ens, dim=1)
        ent = -torch.sum(p * torch.log(p + 1e-8), dim=1)
        cond = (ent * gate).sum() / (gate.sum() + 1e-8)
        p_bar = p.mean(dim=0)
        neg_marg = torch.sum(p_bar * torch.log(p_bar + 1e-8))
        loss = cond + neg_marg

        # Eq. (7)-(9): online logit adjustment
        z_adj = self.ola(z_ens.detach())

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return z_adj