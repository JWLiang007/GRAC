# Gradient-Reweighted Adversarial Camouflage for Physical Object Detection Evasion (ICCV 2025)

## GRAC Training Setup

This guide explains how to download dependencies and dataset files, install required packages, and run training.

## 1) Download Required Files

- `require_pkg.tar`  
	`link: https://pan.baidu.com/s/1SX3-HwB6uQGjQWQ8aGCzLA?pwd=2025`

- `carla_data_scene10_*` (split dataset archive)  
	`link: https://pan.baidu.com/s/1oygtQ9pb8PZooJux07dsfQ?pwd=2025`

## 2) Extract Packages and Dataset

```bash
tar -xvf require_pkg.tar

cat carla_data_scene10_* > data/carla_data_scene10.tar
tar -xf data/carla_data_scene10.tar
```

## 3) Install Dependencies

Install PyTorch (CUDA 11.8 build):

```bash
pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 --index-url https://download.pytorch.org/whl/cu118
```

Install local editable packages:

```bash
cd mmcv_pa && pip install -v -e .
cd ../mmengine_pa && pip install -v -e .
cd ../mmdet_pa && pip install -v -e .
cd ../neural_renderer && pip install -v -e .
```

Please follow the MMDetection documentation to download YOLOv3 model weights, then place the checkpoint in your expected local path.

## 5) Generate Texture

```bash
python train.py
```

## Citation

```bibtex
@inproceedings{liang2025gradient,
  title={Gradient-Reweighted Adversarial Camouflage for Physical Object Detection Evasion},
  author={Liang, Jiawei and Liang, Siyuan and Lou, Tianrui and Zhang, Ming and Li, Wenjin and Fan, Dunqiu and Cao, Xiaochun},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={13880--13889},
  year={2025}
}
```