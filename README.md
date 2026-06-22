# <p align=center>`RGBT-pretraining in TUNI`</p>

This repository provides the RGB-T pretraining code of [TCSVT 2026] "TUNI: Unifying Pre-training and Fine-tuning with Modality-Aware Mutual Learning and Rectification for RGB-T Semantic Segmentation".
Our implementation is modified from the [DFormer](https://github.com/VCIP-RGBD/RGBD-Pretrain) repository. Thanks for their excellent work!

<p align="center">
    <img src="https://github.com/xiaodonguo/TUNI-v2/blob/main/images/fig4.png" width="600"  width="1200"/> <br />
    <em> 
    Figure 3: Illustration of the MI-CML.
    </em>
</p>

## 1. 🚀 Get Start

**1.1. Install**

Enviroment requirement: Pyotrch & timm

```
conda create -n RGBD_Pretrain python=3.10 -y
conda activate RGBD_Pretrain
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113
pip install timm fvcore
```

Higher versions of PyTorch are also supported.


**1.2. Prepare Datasets**

First, you need to prepare the our ImageNet-1k-RGBT dataset (180G).
We share the RGB and pseudo-thermal images (translated by sRGB-TIR) for the ImageNet-1K in the following links:

| [Baidu Netdisk](https://pan.baidu.com/s/10246wf-BdWEZLWns3wIS6w?pwd=49r5)

If the link becomes invalid, please let us know.
Then, create the soft links:

```
ln -s path_to_imagenet datasets/ImageNet
ln -s path_to_imagenet_thermal datasets/Thermal_ImageNet
```

## 2. 🚀 Train.

Regular supervised pre-train (ICRA 2026）
```
bash train.sh
```

MI-CML pre-train (TCSVT 2026）
```
bash train_ml.sh
```

If GPU memory is limited
```
bash trainml_ac.sh
```

After training, the checkpoints will be saved in the path `outputs/XXX', where the XXX is depends on the training config.

>Then, the pretrained checkpoint is endowed with the capacity to encode the RGB-T represetions and can be applied to various RGB-T tasks. 



## Reference
```
@ARTICLE{TUNIv2,
  author={Guo, Xiaodong and Guo, Xianda and Liu, Tong and Deng, Zhihong and Peng, Yanlun and Li, Xiang and Zhou, Wujie},
  journal={IEEE Transactions on Circuits and Systems for Video Technology}, 
  title={TUNI: Unifying Pre-training and Fine-tuning with Modality-Aware Mutual Learning and Rectification for RGB-T Semantic Segmentation}, 
  year={2026},
  doi={10.1109/TCSVT.2026.3701706}
}

@INPROCEEDINGS{TUNI,
  author={Guo, Xiaodong and Liu, Tong and Li, Yike and Lin, Zi'ang and Deng, Zhihong},
  booktitle={2026 IEEE International Conference on Robotics and Automation (ICRA)}, 
  title={TUNI: Real-time RGB-T Semantic Segmentation with Unified Multi-Modal Feature Extraction and Cross-Modal Feature Fusion}, 
  year={2026}
}
```


### Acknowledgment

Our code is heavily based on [sRGB-TIR](https://github.com/RPM-Robotics-Lab/sRGB-TIR/tree/main) and [DFormer](https://github.com/VCIP-RGBD/DFormer/tree/main), thanks for their excellent work!

### License

Code in this repo is for non-commercial use only.
