# Third-Party Notices

## Boundary Detection Project

Portions of the model implementation, data processing, training, and evaluation code are adapted from the authors' earlier emergency lane outer boundary detection project.

These portions retain their original MIT License.

- License: [licenses/Boundary.txt](licenses/Boundary.txt)

## Dynamic Snake Convolution

The coordinate construction and directional convolution operations in `sampling.py` are adapted from DSCNet. The implementation includes modifications to grid sampling, offset accumulation, perspective-adaptive sampling intervals, and multi-branch feature fusion.

The original DSCNet code is distributed under the MIT License.

- Source: [YaoleiQi/DSCNet](https://github.com/YaoleiQi/DSCNet)
- License: [licenses/DSCNet.txt](licenses/DSCNet.txt)

## SegFormer

The backbone architecture follows the MiT-B1 design of SegFormer.

Covered SegFormer materials and derivative works remain subject to the NVIDIA Source Code License, including its non-commercial research or evaluation use restriction.

- Source: [NVlabs/SegFormer](https://github.com/NVlabs/SegFormer)
- License: [licenses/SegFormer.txt](licenses/SegFormer.txt)

## Pretrained Backbone

Training uses the external MiT-B1 pretrained checkpoint provided through OpenMMLab.

MMSegmentation is distributed under the Apache License 2.0. Neither MMSegmentation nor the pretrained checkpoint is bundled with this repository. The checkpoint remains subject to its applicable terms.

- Source: [OpenMMLab MMSegmentation](https://github.com/open-mmlab/mmsegmentation)
- Configuration: [SegFormer MiT-B1](https://github.com/open-mmlab/mmsegmentation/blob/main/configs/segformer/segformer_mit-b1_8xb2-160k_ade20k-512x512.py)

## Dataset

The ELOBFormer dataset is distributed separately through Harvard Dataverse. Users should obtain the dataset from the original source and comply with its applicable terms.

- Dataset: [ELOBFormer v1.0](https://doi.org/10.7910/DVN/GIPO6A)

## Project License

Original project-specific contributions that are not subject to third-party license restrictions are licensed under the MIT License.

All third-party components retain their respective copyright notices and license terms.

This repository grants no additional rights to pretrained weights, trained model weights, or datasets.

See [LICENSE](LICENSE) for details.