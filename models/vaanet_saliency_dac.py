import torch
import torch.nn as nn

from savr.models.vaanet_saliency import VAANet_savr

# VAANet_savr + Grad-CAM (DAC 평가용)
class VAANet_savr_dac(VAANet_savr):
    def __init__(self,
                 snippet_duration=16,
                 sample_size=112,
                 n_classes=8,
                 seq_len=10,
                 pretrained_resnet101_path='',
                 audio_embed_size=256,
                 audio_n_segments=16,
                ):
        super(VAANet_savr_dac, self).__init__(
            snippet_duration=snippet_duration,
            sample_size=sample_size,
            n_classes=n_classes,
            seq_len=seq_len,
            pretrained_resnet101_path=pretrained_resnet101_path,
            audio_embed_size=audio_embed_size,
            audio_n_segments=audio_n_segments
        )

        self._gc_enable = False
        self._gc_activ = None

        target = self._find_last_conv(self.resnet)
        self._gc_handle = target.register_forward_hook(self._gc_save_activation)

    def _find_last_conv(self, module: nn.Module) -> nn.Module:
        last = None
        for m in module.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv2d)):
                last = m
        if last is None:
            raise RuntimeError("No Conv2d/Conv3d found in self.resnet for Grad-CAM target layer.")
        return last

    def _gc_save_activation(self, module, inp, out):
        if not self._gc_enable:
            return
        out_det = out.detach()
        out_det.requires_grad_(True)
        self._gc_activ = out_det
        return out_det

    def forward(self, visual, audio, saliency_map, target_class=None, compute_gradcam=False):
        batch, seq_len = visual.size(0), visual.size(1)
        sample_size = visual.size(-1)
        
        # compute_gradcam=True일 때 VAANet backbone에서 gradient가 흐르도록 하는 플래그
        # (README 안내대로 VAANet models/vaanet.py의 no_grad 한 줄을 바꿔야 동작함)
        self._gc_enable = compute_gradcam
        self._gc_activ = None
        
        output, alpha, beta, gamma = super(VAANet_savr_dac, self).forward(visual, audio, saliency_map)

        if not compute_gradcam:
            return output, alpha, beta, gamma

        # Grad-CAM 계산 (마지막 conv 출력 기준)
        if self._gc_activ is None:
            raise RuntimeError("Grad-CAM activation is None. Hook may not be attached correctly.")

        if target_class is None:
            target_class = output.argmax(dim=1)  # [B]

        score = output.gather(1, target_class.view(-1, 1)).sum()
        grads = torch.autograd.grad(score, self._gc_activ, retain_graph=False, create_graph=False)[0]

        A = self._gc_activ
        if A.dim() == 5:
            # [N, C, T, H, W]
            w = grads.mean(dim=(2, 3, 4), keepdim=True)
            cam3 = torch.relu((w * A).sum(dim=1))   # [N, T, H, W]
            cam2 = cam3.mean(dim=1)                 # [N, H, W]
        else:
            w = grads.mean(dim=(2, 3), keepdim=True)
            cam2 = torch.relu((w * A).sum(dim=1))   # [N, H, W]

        cam2 = cam2 / (cam2.amax(dim=(1, 2), keepdim=True) + 1e-6)

        cam2_up = torch.nn.functional.interpolate(
            cam2.unsqueeze(1),
            size=(sample_size, sample_size),
            mode='bilinear',
            align_corners=False
        ).squeeze(1)  # [N, H, W]

        cam_map = cam2_up.view(seq_len, batch, sample_size, sample_size).permute(1, 0, 2, 3).contiguous()  # [B, Seq, H, W]

        return output, alpha, beta, gamma, cam_map