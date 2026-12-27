# Task 1 - Baseline CNN

## Overview

This task implements a baseline Convolutional Neural Network (CNN) for facial expression recognition using the FER2013 dataset.

## Dataset

- Training samples: 22,967
- Validation samples: 5,742
- Testing samples: 7,178
- Image size: 48 × 48 pixels
- Image format: Grayscale
- Number of classes: 7

## Model Configuration

- Convolutional layers: 2
- Filters: 32 and 64
- Fully connected units: 128
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 64
- Epochs: 20
- Loss function: CrossEntropyLoss
- Total parameters: 1,199,495
- Random seed: 42

## Results

| Metric | Value |
|---|---:|
| Test Accuracy | 51.91% |
| Macro Precision | 52.86% |
| Macro Recall | 47.17% |
| Macro F1 Score | 48.47% |
| Test Loss | 1.2628 |
| Best Validation Loss | 1.2861 |
| Best Epoch | 3 |

## Observations

The training loss decreased throughout training, while the validation loss increased after the early epochs. This indicates overfitting. The model checkpoint with the lowest validation loss was selected for testing.

The baseline results will be used to compare the model improvements in Task 2.

## Project Files

- Baseline_CNN.ipynb - Model implementation and training
- model_config.json - Model configuration
- class_mapping.json - Class labels
- results/ - Evaluation results and graphs
- splits/ - Dataset split indices

## Environment

The model was trained using PyTorch in Google Colab with an NVIDIA Tesla T4 GPU.