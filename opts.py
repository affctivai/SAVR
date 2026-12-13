import sys
import argparse

# VAANet 원본 옵션 (VE8 기본값이 모두 들어 있음)
from opts import parse_opts as vaanet_parse_opts


def parse_opts():
    # 원본에 없는 SAVR용 옵션 2개만 여기서 먼저 읽음
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--saliency_path', default='VideoEmotion8--saliency', type=str,
                        help='Local path of saliency maps')
    parser.add_argument('--checkpoint_path', default='', type=str,
                        help='Path of the saved model checkpoint (.pth), used for DAC evaluation')
    savr_args, remaining = parser.parse_known_args()

    # 나머지 옵션은 원본 VAANet의 parse_opts가 처리
    sys.argv = [sys.argv[0]] + remaining
    opt = vaanet_parse_opts()

    opt.saliency_path = savr_args.saliency_path
    opt.checkpoint_path = savr_args.checkpoint_path
    return opt