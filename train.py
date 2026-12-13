# VAANet 원본 train.py
import train as vaanet_train


class ModelWithSaliency(object):
    # 원본 train_epoch는 model(visual, audio)로 호출하므로, 저장해 둔 saliency를 함께 넘겨 주는 연결 장치
    def __init__(self, model):
        self.model = model
        self.saliency_map = None

    def train(self):
        self.model.train()

    def __call__(self, visual, audio):
        return self.model(visual, audio, self.saliency_map)


class SaliencyDataLoader(object):
    # batch마다 saliency를 꺼내 ModelWithSaliency에 넘겨 두고, 나머지 4개 값만 원본 train_epoch에 전달
    def __init__(self, data_loader, model_with_saliency):
        self.data_loader = data_loader
        self.model_with_saliency = model_with_saliency

    def __len__(self):
        return len(self.data_loader)

    def __iter__(self):
        for visual, saliency_map, target, audio, visualization_item in self.data_loader:
            assert saliency_map.size(0) == visual.size(0), "Batch sizes of visual and saliency do not match."
            self.model_with_saliency.saliency_map = saliency_map.cuda()
            yield visual, target, audio, visualization_item


def train_epoch(epoch, data_loader, model, criterion, optimizer, opt, class_names, writer):
    # 원본 train_epoch와 같은 인자를 받고, saliency만 추가로 처리해 원본을 실행
    model_with_saliency = ModelWithSaliency(model)
    vaanet_train.train_epoch(epoch, SaliencyDataLoader(data_loader, model_with_saliency), model_with_saliency,
                             criterion, optimizer, opt, class_names, writer)