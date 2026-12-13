import torch
import torch.nn as nn
from models.vaanet import VAANet
# SAVR: Saliency-Aware Visual Reweighting (VAANet 백본 출력에 적용)

class VAANet_savr(VAANet):
    def __init__(self,
                 snippet_duration=16,
                 sample_size=112,
                 n_classes=8,
                 seq_len=10,
                 pretrained_resnet101_path='',
                 audio_embed_size=256,
                 audio_n_segments=16,
                ):
        super(VAANet_savr, self).__init__(
            snippet_duration=snippet_duration,
            sample_size=sample_size,
            n_classes=n_classes,
            seq_len=seq_len,
            pretrained_resnet101_path=pretrained_resnet101_path,
            audio_embed_size=audio_embed_size,
            audio_n_segments=audio_n_segments
        )

        self._saliency = None
        self.resnet.register_forward_hook(self._savr_hook)

    def _savr_hook(self, module, inputs, F):
        saliency_map = self._saliency
        batch, seq_len, _, snippet_duration, sample_size, _ = saliency_map.size()

        # --- Feature Map 레벨 Saliency 적용 로직 ---
        saliency_map = saliency_map.transpose(0, 1).contiguous()  # [Seq,B,1,D,H,W]
        saliency_map_flat = saliency_map.view(seq_len * batch, 1, snippet_duration, sample_size, sample_size)

        saliency_map_flat = saliency_map_flat.to(F.device, dtype=F.dtype)

        # 1) feature map 해상도(T',H',W')로 리사이즈
        saliency_resized = nn.functional.adaptive_avg_pool3d(
            saliency_map_flat, (F.size(2), F.size(3), F.size(4))
        )  # [N,1,T',H',W']


        # 2) 평균 1 정규화 + clamp (feature-level)
        S = saliency_resized.clamp_min(0)

        # 시간축(T')은 유지하고, 공간(H',W')만 평균=1로 맞추기
        S_mean = S.mean(dim=(-2, -1), keepdim=True)   # [N,1,T',1,1]
        S_norm = S / (S_mean + 1e-6)

        # 너무 커지는 것 방지
        S_norm = S_norm.clamp(0.0, 3.0)

        # 채널로 확장해서 feature에 적용
        saliency_mask = S_norm.expand_as(F)          # [N,C,T',H',W']

        # 3) residual reweighting (논문 식 (5), alpha = 0.5)
        F = 0.5 * F + (1 - 0.5) * (F * saliency_mask)

        return F

    def forward(self, visual: torch.Tensor, audio: torch.Tensor, saliency_map: torch.Tensor):
        
        self._saliency = saliency_map
        return super(VAANet_savr, self).forward(visual, audio)
            