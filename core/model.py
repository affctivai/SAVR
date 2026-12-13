# SAVR 모델 (VAANet_savr: 학습/평가용, VAANet_savr_dac: DAC 평가용)
from savr.models.vaanet_saliency import VAANet_savr
from savr.models.vaanet_saliency_dac import VAANet_savr_dac


def generate_model_savr(opt):
    model = VAANet_savr(
        snippet_duration=opt.snippet_duration,
        sample_size=opt.sample_size,
        n_classes=opt.n_classes,
        seq_len=opt.seq_len,
        audio_embed_size=opt.audio_embed_size,
        audio_n_segments=opt.audio_n_segments,
        pretrained_resnet101_path=opt.resnet101_pretrained
    )
    model = model.cuda()
    return model, model.parameters()

def generate_model_savr_dac(opt):
    model = VAANet_savr_dac(
        snippet_duration=opt.snippet_duration,
        sample_size=opt.sample_size,
        n_classes=opt.n_classes,
        seq_len=opt.seq_len,
        audio_embed_size=opt.audio_embed_size,
        audio_n_segments=opt.audio_n_segments,
        pretrained_resnet101_path=opt.resnet101_pretrained
    )
    model = model.cuda()
    return model, model.parameters()