# SAVR

This is the official implementation of **"Guiding Visual Evidence with Saliency Maps for Video Emotion Recognition"** (ACCV 2026). [[PDF]](https://openaccess.thecvf.com/content/ACCV2026/papers/Lee_Guiding_Visual_Evidence_with_Saliency_Maps_for_Video_Emotion_Recognition_ACCV_2026_paper.pdf) [[link]](https://openaccess.thecvf.com/content/ACCV2026/html/Lee_Guiding_Visual_Evidence_with_Saliency_Maps_for_Video_Emotion_Recognition_ACCV_2026_paper.html)

SAVR (Saliency-Aware Visual Reweighting) is a model-agnostic module that reweights the visual features of video emotion recognition models using predicted saliency maps, amplifying salient regions and suppressing less salient ones. It introduces no additional learnable parameters. This repository provides SAVR applied to **VAANet** on the **VideoEmotion-8 (VE8)** dataset, including the Difference After Covering (DAC) evaluation.

## Overview

![SAVR](images/Fig2.png)

An input video is processed by a visual backbone to extract feature maps, which are then reweighted by SAVR before being passed into the subsequent emotion recognition pipeline. SAVR combines the original feature map and its saliency-weighted version in a residual manner, controlled by the balance parameter α.

## Setup with VAANet

This code runs on top of the official [VAANet](https://github.com/maysonma/VAANet) implementation. Clone VAANet first, then clone this repository inside it as `savr`:

```bash
git clone https://github.com/maysonma/VAANet.git
cd VAANet
git checkout cc54211
git clone https://github.com/affctivai/SAVR.git savr
```

```
VAANet/
├── core/ datasets/ models/ transforms/ ...   # VAANet (unchanged)
└── savr/                                      # this repository
    ├── models/        # VAANet + SAVR, VAANet + SAVR with Grad-CAM (for DAC)
    ├── datasets/      # VE8 dataset with saliency maps
    ├── transforms/    # transforms for saliency maps
    ├── core/
    ├── main_savr.py       # training
    └── main_savr_dac.py   # ACC / F1 / DAC evaluation
```

## Prepare the Python virtual environment

Run the following commands in the `VAANet` folder.

```bash
conda create -n savr python=3.9
conda activate savr
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r savr/requirements.txt
```

Please install PyTorch for your CUDA version (see [pytorch.org](https://pytorch.org)). Use the `requirements.txt` of this repository, not the one in the VAANet repository.

## Prepare the dataset

Prepare the VE8 frames, audio, and annotation files following the [VAANet](https://github.com/maysonma/VAANet) instructions.

Saliency maps are predicted with [RecSal-Net](https://github.com/affctivai/RecSal-Net). Generate a grayscale saliency map for every frame and save it with the same folder structure, file names, and resolution as the frames:

```
<root_path>/
├── VideoEmotion8--imgs/<class>/<video>/000001.jpg ...
├── VideoEmotion8--saliency/<class>/<video>/000001.jpg ...
├── VideoEmotion8--mp3/<class>/<video>.mp3
└── ve8_01.json
```

Download the 3D ResNet-101 pretrained on Kinetics (`resnet-101-kinetics.pth`) from [3D-ResNets-PyTorch](https://github.com/kenshohara/3D-ResNets-PyTorch).

## Run the code

Run the following commands from the `VAANet` folder.

### Training

```bash
python -m savr.main_savr --root_path <root_path> --resnet101_pretrained <path>/resnet-101-kinetics.pth
```

### Evaluation (ACC / F1 / DAC)

To compute Grad-CAM for DAC, gradients need to flow through the VAANet backbone. In `VAANet/models/vaanet.py`, replace line 57

```python
        with torch.no_grad():
```

with

```python
        with torch.set_grad_enabled(getattr(self, '_gc_enable', False)):
```

This change enables gradients only during DAC evaluation and does not affect training or evaluation results. Then run (with a batch size of 2 or larger):

```bash
python -m savr.main_savr_dac --root_path <root_path> --resnet101_pretrained <path>/resnet-101-kinetics.pth --checkpoint_path <checkpoint>.pth
```

The evaluation prints `acc_round1` (ACC), `f1_round1` (F1), and `dac_acc` (DAC).

## Cite

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{lee2026guiding,
  title     = {Guiding Visual Evidence with Saliency Maps for Video Emotion Recognition},
  author    = {Lee, Sumin and Woo, ChaeEun and Kim, Byung Hyung},
  booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
  pages     = {5874--5886},
  year      = {2026}
}
```

## Reference

This code is built upon the official implementation of [VAANet](https://github.com/maysonma/VAANet).
