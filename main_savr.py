# VAANet + SAVR 학습 (VideoEmotion-8)
# VAANet 원본 모듈
from core.loss import get_loss
from core.optimizer import get_optim

from transforms.temporal import TSN
from transforms.target import ClassLabel

# SAVR 모듈
from savr.opts import parse_opts
from savr.core.model import generate_model_savr
from savr.core.utils import local2global_path, get_spatial_transform, get_saliency_transform
from savr.core.dataset import get_training_set, get_validation_set, get_data_loader

from savr.train import train_epoch
from savr.validation import val_epoch

from tensorboardX import SummaryWriter

def main():
    opt = parse_opts()
    local2global_path(opt)

    # train
    spatial_transform = get_spatial_transform(opt, 'train')
    saliency_transform = get_saliency_transform(opt, 'train', spatial_transform)
    temporal_transform = TSN(seq_len=opt.seq_len, snippet_duration=opt.snippet_duration, center=False)
    target_transform = ClassLabel()
    training_data = get_training_set(opt, spatial_transform, temporal_transform, target_transform, saliency_transform)
    train_loader = get_data_loader(opt, training_data, shuffle=True)

    # validation
    spatial_transform = get_spatial_transform(opt, 'val')
    saliency_transform = get_saliency_transform(opt, 'val', spatial_transform)
    temporal_transform = TSN(seq_len=opt.seq_len, snippet_duration=opt.snippet_duration, center=True)
    target_transform = ClassLabel()
    validation_data = get_validation_set(opt, spatial_transform, temporal_transform, target_transform, saliency_transform)
    val_loader = get_data_loader(opt, validation_data, shuffle=False)

    model, parameters = generate_model_savr(opt)

    criterion = get_loss(opt)
    criterion = criterion.cuda()
    optimizer = get_optim(opt, parameters)

    writer = SummaryWriter(logdir=opt.log_path)

    for i in range(1, opt.n_epochs + 1):
        train_epoch(i, train_loader, model, criterion, optimizer, opt, training_data.class_names, writer)
        val_epoch(i, val_loader, model, criterion, opt, writer, optimizer)

    writer.close()


if __name__ == "__main__":
    main()