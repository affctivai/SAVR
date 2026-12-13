import os
import functools

import torch
from PIL import Image

# VAANet 원본 VE8Dataset (상속용으로 이름을 바꿔 import)
from datasets.ve8 import VE8Dataset as VAANet_VE8Dataset, get_default_video_loader

def pil_saliency_loader(path):
    with open(path, 'rb') as f:
        with Image.open(f) as img:
            return img.convert('L')

def get_default_saliency_image_loader():
    return pil_saliency_loader

# snippet 프레임 번호에 해당하는 saliency map 로드 (파일 이름: 000001.jpg)
def saliency_loader(saliency_dir_path, frame_indices, n_frames, saliency_image_loader):
    # n_frames는 사용하지 않음 (기존 함수 인자 형태 유지)
    video = []
    for i in frame_indices:
        saliency_path = os.path.join(saliency_dir_path, '{:06d}.jpg'.format(i))
        assert os.path.exists(saliency_path), "image does not exists"
        video.append(saliency_image_loader(saliency_path))
    return video

def get_default_saliency_loader():
    saliency_image_loader = get_default_saliency_image_loader()
    return functools.partial(saliency_loader, saliency_image_loader=saliency_image_loader)


# 원본 VE8Dataset이 고른 snippet 프레임 번호를 기억 (saliency map도 같은 프레임으로 로드하기 위해)
class RecordTemporalTransform(object):
    def __init__(self, temporal_transform):
        self.temporal_transform = temporal_transform
        self.last_snippets_frame_idx = None

    def __call__(self, frame_indices):
        self.last_snippets_frame_idx = self.temporal_transform(frame_indices)
        return self.last_snippets_frame_idx
    
# 원본 VE8Dataset을 상속해 saliency map을 함께 반환
class VE8Dataset(VAANet_VE8Dataset):
    def __init__(self,
                 video_path,
                 audio_path,
                 annotation_path,
                 saliency_path,
                 subset,
                 fps=30,
                 spatial_transform=None,
                 temporal_transform=None,
                 target_transform=None,
                 saliency_transform=None,
                 get_loader=get_default_video_loader,
                 get_saliency_loader=get_default_saliency_loader,
                 need_audio=True):        
        super(VE8Dataset, self).__init__(
            video_path,
            audio_path,
            annotation_path,
            subset,
            fps,
            spatial_transform,
            RecordTemporalTransform(temporal_transform),
            target_transform,
            get_loader=get_loader,
            need_audio=need_audio
        )

        self.saliency_transform = saliency_transform
        self.saliency_loader = get_saliency_loader()
        
        # saliency 경로: <saliency_path>/<class>/<video_id>/000001.jpg
        for data_item in self.data:
            label_name = self.class_names[data_item['label']]
            item_saliency_path = os.path.join(saliency_path, label_name, data_item['video_id'])
            assert os.path.exists(item_saliency_path), item_saliency_path
            data_item['saliency'] = item_saliency_path

    def __getitem__(self, index):
        # 비디오, 라벨, 오디오는 원본 VE8Dataset이 처리
        snippets, target, audios, visualization_item = super(VE8Dataset, self).__getitem__(index)
        data_item = self.data[index]  
        saliency_path = data_item['saliency']
        n_frames = data_item['n_frames']
        
        snippets_frame_idx = self.temporal_transform.last_snippets_frame_idx
        
        # saliency map 로드
        saliency_snippets = []
        for snippet_frame_idx in snippets_frame_idx:
            saliency_snippet = self.saliency_loader(saliency_path, snippet_frame_idx, n_frames)
            saliency_snippets.append(saliency_snippet)

        # 비디오 쪽에서 정해진 crop 위치를 saliency에도 적용
        self.saliency_transform.randomize_parameters()
        
        # 동기화 확인
        spatial_crop_pos = self.spatial_transform.f1_1.crop_position
        saliency_crop_pos = self.saliency_transform.f1_1.crop_position
        assert spatial_crop_pos == saliency_crop_pos, "Crop positions do not match!"

        # saliency 변환
        saliency_snippets_transformed = []
        for saliency_snippet in saliency_snippets:
            saliency_snippet = [self.saliency_transform(saliency) for saliency in saliency_snippet]
            saliency_snippet = torch.stack(saliency_snippet, 0).permute(1, 0, 2, 3)
            saliency_snippets_transformed.append(saliency_snippet)
        saliency_snippets = saliency_snippets_transformed
        saliency_snippets = torch.stack(saliency_snippets, 0)

        return snippets, saliency_snippets, target, audios, visualization_item
