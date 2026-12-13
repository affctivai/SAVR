# saliency map을 함께 반환하는 VE8Dataset
from savr.datasets.ve8 import VE8Dataset
# VAANet 원본 함수 (수정 없이 그대로 사용)
from core.dataset import get_data_loader


def get_ve8(opt, subset, transforms, saliency_transform):
    spatial_transform, temporal_transform, target_transform = transforms
    return VE8Dataset(
        opt.video_path,
        opt.audio_path,
        opt.annotation_path,
        opt.saliency_path,
        subset,
        opt.fps,
        spatial_transform,
        temporal_transform,
        target_transform,
        saliency_transform,
        need_audio=True
    )


def get_training_set(opt, spatial_transform, temporal_transform, target_transform, saliency_transform):
    transforms = [spatial_transform, temporal_transform, target_transform]

    if opt.dataset == 've8':
        return get_ve8(opt, 'training', transforms, saliency_transform)
    else:
        raise Exception


def get_validation_set(opt, spatial_transform, temporal_transform, target_transform, saliency_transform):
    transforms = [spatial_transform, temporal_transform, target_transform]

    if opt.dataset == 've8':
        return get_ve8(opt, 'validation', transforms, saliency_transform)
    else:
        raise Exception


def get_test_set(opt, spatial_transform, temporal_transform, target_transform, saliency_transform):
    transforms = [spatial_transform, temporal_transform, target_transform]

    if opt.dataset == 've8':
        return get_ve8(opt, 'validation', transforms, saliency_transform)
    else:
        raise Exception

