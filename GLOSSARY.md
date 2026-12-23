# Glossary

本项目的领域术语。只描述概念，不描述实现。

## CT

Computed Tomography，计算机断层扫描；本项目生成和处理的主要医学影像模态。

## MR

Magnetic Resonance，磁共振；与 CT 区分，项目名中的 `CTMR` 表示同时覆盖 CT/MR 的生成场景。

## Diffusion model

扩散模型，通过逐步去噪生成影像的模型；不要与用于图像重建或分类的普通 U-Net 混称。

## Latent space

潜在空间，VAE 编码后的低维表示空间；扩散模型在其中进行训练和推理。

## VAE

Variational Autoencoder，变分自编码器，用于在影像空间与 latent space 之间转换。

## Mask

分割掩码，描述器官、病灶或身体区域的标注；可作为生成影像的条件，也可作为生成结果。

## Condition / Conditioning

条件 / 条件引导，输入模型以约束生成结果的信息，例如 mask；与无条件生成区分。

## ControlNet

向扩散模型加入空间条件控制的网络，用于 image-from-mask 等条件生成任务。
