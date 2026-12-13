import os

# VAANet 원본 함수 (수정 없이 그대로 사용)
# AverageMeter, calculate_accuracy는 다른 파일이 savr.core.utils에서 import할 수 있도록 여기서 불러 둠
from core.utils import AverageMeter, calculate_accuracy
from core.utils import local2global_path as vaanet_local2global_path
from core.utils import process_data_item as vaanet_process_data_item
from core.utils import run_model as vaanet_run_model
from transforms.spatial import Preprocessing

from savr.transforms.spatial import Preprocessing_saliency


def local2global_path(opt):
    vaanet_local2global_path(opt)
    # saliency 경로만 추가
    opt.saliency_path = os.path.join(opt.root_path, opt.saliency_path)
    
# saliency map과 프레임의 위치 대응을 유지하기 위해 모든 모드에서 증강을 끔 (논문 4.2절)
def get_spatial_transform(opt, mode):
    if mode == "train":
        return Preprocessing(size=opt.sample_size, is_aug=False, center=False)
    elif mode == "val":
        return Preprocessing(size=opt.sample_size, is_aug=False, center=True)
    elif mode == "test":
        return Preprocessing(size=opt.sample_size, is_aug=False, center=True)
    else:
        raise Exception

def get_saliency_transform(opt, mode, spatial_transform):
    if mode == "train":
        return Preprocessing_saliency(original_preprocessing_instance=spatial_transform)
    elif mode == "val":
        return Preprocessing_saliency(original_preprocessing_instance=spatial_transform)
    elif mode == "test":
        return Preprocessing_saliency(original_preprocessing_instance=spatial_transform)
    else:
        raise Exception


def process_data_item(opt, data_item):
    visual, saliency_data_tensor, target, audios_data_tensor, visualization_item_data_batch = data_item

    # 비디오, 라벨, 오디오는 원본이 처리
    visual, target, audios_data_tensor, visualization_item_data_batch, batch = vaanet_process_data_item(
        opt, (visual, target, audios_data_tensor, visualization_item_data_batch))

    # saliency만 추가로 처리
    saliency_data_tensor = saliency_data_tensor.cuda()
    assert saliency_data_tensor.size(0) == batch, "Batch sizes of visual and saliency do not match."

    return visual, saliency_data_tensor, target, audios_data_tensor, visualization_item_data_batch, batch

def run_model(opt, inputs, model, criterion, i=0, print_attention=True, period=30, return_attention=False):
    visual, target, audio, saliency_map = inputs

    # 원본 run_model은 model(visual, audio)로 호출하므로, saliency를 미리 넣어 둔 함수로 모델을 감싸서 넘김
    def model_with_saliency(visual, audio):
        return model(visual, audio, saliency_map)

    return vaanet_run_model(opt, [visual, target, audio], model_with_saliency, criterion,
                            i, print_attention, period, return_attention)
