# Thoracic Organ Segmentation with U-Net

Caio Gould  
Stanford CS230: Deep Learning — Autumn 2026

## Overview

This project investigates coarse-to-fine localization, network dimensionality, and generalization strategies for automated thoracic organ segmentation using the 2017 AAPM Lung CT Segmentation Challenge (LCTSC) dataset [1, 2].

The pipeline uses a coarse 3D U-Net for organ localization and organ-specific fine U-Nets for segmentation. Experiments compare 2D, 2.5D, and 3D architectures, spatial augmentation, loss functions, oversampling, and regularization.

## Results

The final pipeline with organ-specific 2D fine networks achieves a mean test Dice of 0.8738 across 24 held-out CT volumes, with a 60% reduction in training time to selected checkpoints relative to full-image 2D segmentation.

## Repository Organization

- `processing/`: CT preprocessing, resampling, data consolidation, localization, and organ crop generation.
- `training/`: U-Net training notebooks and experimental configurations.
- `evaluation/`: Model evaluation and experimental analysis notebooks.
- `results/`: Training histories, evaluation metrics, and selected figures.

## Dataset

The LCTSC dataset is publicly available through The Cancer Imaging Archive (TCIA) under the Creative Commons Attribution 3.0 (CC BY 3.0) license:

https://doi.org/10.7937/K9/TCIA.2017.3R3FVZ08

Raw and processed CT volumes are not included in this repository.

## Trained Models

The trained coarse and fine model checkpoints are available under
[Releases](https://github.com/caiofg4/thoracic-organ-segmentation/releases).
Download the checkpoints and place them in a local `best_models/` directory.

## Execution

Preprocessing and evaluation were performed locally, while most model training was performed on Kaggle using two NVIDIA T4 GPUs. File paths may need to be adjusted to reflect the local directory structure and dataset locations. Experiment-specific hyperparameters may also need to be adjusted to reproduce individual experiments.

## Acknowledgments

The U-Net architecture is based on Ronneberger et al. (2015) [3], and its implementation was adapted from the DeepLearning.AI Convolutional Neural Networks image segmentation programming assignment [4]. The coarse-to-fine pipeline was independently implemented based on the approach of Feng et al. (2019) [5].

## References

[1] Yang, J., Sharp, G., Veeraraghavan, H., Van Elmpt, W., Dekker, A., Lustberg, T., and Gooding, M. (2017). Data from Lung CT Segmentation Challenge (LCTSC). The Cancer Imaging Archive. https://doi.org/10.7937/K9/TCIA.2017.3R3FVZ08

[2] Yang, J., et al. (2018). Autosegmentation for thoracic radiation treatment planning: A grand challenge at AAPM 2017. *Medical Physics*, 45(10), 4568–4581. https://doi.org/10.1002/mp.13131

[3] Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 234–241. https://doi.org/10.1007/978-3-319-24574-4_28

[4] Ng, A., and DeepLearning.AI. (n.d.). Image segmentation with U-Net. Programming assignment, Convolutional Neural Networks, Course 4 of the Deep Learning Specialization, Object Detection module. https://www.coursera.org/learn/convolutional-neural-networks

[5] Feng, X., Qing, K., Tustison, N. J., Meyer, C. H., and Chen, Q. (2019). Deep convolutional neural network for segmentation of thoracic organs-at-risk using cropped 3D images. *Medical Physics*, 46(5), 2169–2180. https://doi.org/10.1002/mp.13466
