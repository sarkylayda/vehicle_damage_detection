# Vehicle Damage Detection Using Faster R-CNN

## Project Overview

This project was developed for the CENG 476 – Introduction to Deep Learning course.

The main objective of the project is to automatically detect and localize different types of vehicle damage from images using a deep learning based object detection model.

The project uses Faster R-CNN with a ResNet50-FPN backbone and transfer learning. A custom prediction head including Batch Normalization, ReLU activation, and Dropout was implemented to improve model generalization.

---

## Dataset

The project uses the VehiDE vehicle damage dataset.

Dataset statistics used in the project:

- Training images: 11,621
- Validation images: 2,324
- Number of damage classes: 7
- Total model classes: 8 (7 damage classes + background)

### Damage Classes

1. Broken Light
2. Missing Part
3. Dent
4. Crack
5. Puncture / Hole
6. Paint Scratch
7. Broken Glass

Polygon annotations provided in the dataset are converted into bounding boxes for object detection.

---

## Model Architecture

The object detection model is based on:

**Faster R-CNN + ResNet50-FPN**

The model uses a pretrained ResNet50-FPN backbone through transfer learning.

The original Fast R-CNN prediction head was replaced with a custom head.

### Custom Prediction Head

The custom head contains:

- Fully Connected Layer
- Batch Normalization
- ReLU Activation
- Dropout (0.30)
- Classification branch
- Bounding-box regression branch

The model predicts both:

- Damage class
- Damage location using bounding boxes

---

## Generalization Techniques

Several techniques were used to improve generalization and reduce overfitting.

### Batch Normalization

Batch Normalization was added to the custom prediction head to stabilize the learned feature representations.

### Dropout

A dropout rate of **0.30** was used to reduce overfitting.

### Weight Regularization

Weight decay was applied through the AdamW optimizer.

```python
weight_decay = 0.0005
