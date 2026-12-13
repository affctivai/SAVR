# 학습된 SAVR의 ACC, F1, DAC 평가
import torch
import numpy as np
import random

# VAANet 원본 모듈
from core.loss import get_loss
from transforms.temporal import TSN
from transforms.target import ClassLabel

# SAVR 모듈
from savr.opts import parse_opts
from savr.core.model import generate_model_savr_dac
from savr.core.utils import local2global_path, get_spatial_transform, get_saliency_transform
from savr.core.dataset import get_validation_set, get_data_loader
from savr.validation_dac import val_epoch

from tensorboardX import SummaryWriter

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    opt = parse_opts()
    local2global_path(opt)

    set_seed(42)

    # validation
    spatial_transform = get_spatial_transform(opt, 'test')
    saliency_transform = get_saliency_transform(opt, 'test', spatial_transform)
    temporal_transform = TSN(seq_len=opt.seq_len, snippet_duration=opt.snippet_duration, center=True)
    target_transform = ClassLabel()
    validation_data = get_validation_set(opt, spatial_transform, temporal_transform, target_transform, saliency_transform)
    val_loader = get_data_loader(opt, validation_data, shuffle=False)

    
    model, _ = generate_model_savr_dac(opt)

    if opt.checkpoint_path:
        checkpoint = torch.load(opt.checkpoint_path, map_location='cuda:0') # GPU 0에 로드
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'], strict=True)
        else: # state_dict만 직접 저장된 경우
            model.load_state_dict(checkpoint)
        print(f"Loaded pretrained model from {opt.checkpoint_path}")
    else:
        print("Warning: No checkpoint path provided. Model will run inference on randomly initialized weights or default pretrained weights.")

    criterion = get_loss(opt)
    criterion = criterion.cuda()

    writer = SummaryWriter(logdir=opt.log_path)

    results = val_epoch(0, val_loader, model, criterion, opt, writer)
    print(results)

    writer.close()


if __name__ == "__main__":
    main()