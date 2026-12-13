import numpy as np
from PIL import Image

# VAANet 원본 transform을 import해서 사용
# - SpatialTransform: Preprocessing_saliency의 부모 클래스
# - RandomCenterCornerCrop, ToTensor: __init__에서 사용
# - HorizontalFlip, RandomRotation: 증강 동기화 부분의 isinstance 검사에서 사용
from transforms.spatial import SpatialTransform, RandomCenterCornerCrop, ToTensor, HorizontalFlip, RandomRotation

class Preprocessing_saliency(SpatialTransform):
    def __init__(self, original_preprocessing_instance):
        super(Preprocessing_saliency, self).__init__()
        self.original_preprocessing = original_preprocessing_instance

        self.size = original_preprocessing_instance.f1_1.size
        # saliency용 crop 객체를 따로 만들고, crop 위치는 randomize_parameters()에서 비디오 쪽과 맞춤
        self.f1_1 = RandomCenterCornerCrop(self.size)
        self.f1_2 = original_preprocessing_instance.f1_2
        self.f3 = ToTensor(norm_value=255)

    def __call__(self, img):
        # 1) 크롭 동기화
        if not self.original_preprocessing.center:
            # self.f1_1.crop_position은 randomize_parameters에서 이미 설정됨
            img = self.f1_1(img)
        else:
            img = self.f1_2(img)

        f2 = getattr(self.original_preprocessing, "f2", None)
        
        # 2) 변형 동기화
        if self.original_preprocessing.is_aug and f2 is not None:
            if f2.p < f2.prob:
                # RandomChoice가 선택한 하나의 변환
                t = f2.transform.transfrom_to_apply
                # 2-1) 좌우 뒤집기 동기화
                if isinstance(t, HorizontalFlip):
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                # 2-2) 회전 동기화 (같은 angle로)
                elif isinstance(t, RandomRotation):
                    img = img.rotate(t.angle, t.interpolation)
                # 2-3) 밝기 증강은 saliency에는 적용하지 않음

        # 원본 VAANet의 ToTensor는 흑백(L 모드) PIL 이미지를 받으면 None을 반환함
        # → [H, W, 1] numpy 배열로 바꿔 넘기면 [1, H, W], 0~1 범위로 변환됨
        img = self.f3(np.array(img)[:, :, None])
        return img

    def randomize_parameters(self):
        # 원본 Preprocessing에서 결정된 crop 위치를 그대로 가져와 설정.
        self.f1_1.crop_position = self.original_preprocessing.f1_1.crop_position