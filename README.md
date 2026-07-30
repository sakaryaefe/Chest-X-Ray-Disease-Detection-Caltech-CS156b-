# Automated Disease Detection from Chest X-Ray Images

## CS 156b — Learning Systems, Caltech

This project developed an end-to-end deep learning pipeline for automatically identifying diseases and clinical conditions from chest X-ray images. Working as part of a team in Caltech’s CS 156b course, we trained and evaluated several computer vision architectures for medical image classification.

My primary contribution focused on **model development and experimentation**, including implementing neural network architectures, configuring training pipelines, running large-scale experiments, and comparing model performance.

---

## Project Overview

Chest X-rays are among the most commonly used medical imaging modalities. However, interpreting them accurately requires substantial clinical expertise and time.

The objective of this project was to develop a machine learning system that could:

* Process chest X-ray images automatically
* Detect visual patterns associated with medical conditions
* Predict the disease labels represented in each image
* Produce standardized predictions for evaluation
* Compare multiple deep learning architectures under a consistent training framework

The project required both computer vision model development and reliable machine learning infrastructure for training on a large medical imaging dataset.

---

## My Contributions

My primary responsibility was developing and evaluating the deep learning models used in the project.

### Model Development

I implemented and tested multiple convolutional and transformer-based architectures, including:

* **DenseNet121**
* **ResNet34**
* **ResNet50**
* **EfficientNet-B0**
* **EfficientNet-B3**
* **Vision Transformer ViT-B/16**

I adapted these architectures for chest X-ray classification by replacing their original classification heads with task-specific output layers.

### Training Pipeline

I contributed to a configurable PyTorch training pipeline supporting:

* Transfer learning from pretrained ImageNet weights
* Progressive backbone unfreezing
* Separate learning rates for the classification head and backbone
* Learning-rate warmup
* Exponential moving average of model parameters
* Gradient clipping
* Mini-batch GPU training
* Model checkpointing
* Automated inference and submission-file generation

### Experimental Evaluation

I ran controlled experiments across different:

* Model architectures
* Batch sizes
* Image resolutions
* Learning rates
* Numbers of training epochs
* Backbone freezing strategies
* Optimization settings

These experiments helped us compare model accuracy, computational cost, convergence behavior, and generalization performance.

### Computing Infrastructure

The models were trained on Caltech’s high-performance computing infrastructure using NVIDIA H100 GPUs.

I worked with:

* SLURM job scheduling
* GPU resource allocation
* Training logs and error files
* Virtual Python environments
* Large image datasets
* Automated model-output generation

---

## Machine Learning Pipeline

The overall workflow consisted of the following stages:

```text
Chest X-Ray Images
        │
        ▼
Image Loading and Preprocessing
        │
        ▼
Data Augmentation and Normalization
        │
        ▼
Deep Learning Model
        │
        ▼
Disease Probability Predictions
        │
        ▼
Thresholding / Output Formatting
        │
        ▼
Evaluation and Submission File
```

---

## Model Architectures

### DenseNet121

DenseNet121 was one of the strongest architectures tested during the project. Its dense connectivity pattern allows features from earlier layers to be reused throughout the network, which can be particularly useful for detecting subtle structures in medical images.

### ResNet34 and ResNet50

Residual networks were tested as reliable convolutional baselines. Their skip connections make it possible to train deeper networks while reducing optimization difficulties caused by vanishing gradients.

### EfficientNet

EfficientNet-B0 and EfficientNet-B3 were evaluated to study the tradeoff between predictive performance and computational efficiency. EfficientNet scales network depth, width, and input resolution in a coordinated manner.

### Vision Transformer

A ViT-B/16 model was also incorporated into the pipeline. Unlike convolutional neural networks, the Vision Transformer divides an image into patches and uses self-attention to model relationships between different regions of the X-ray.

---

## Representative Training Configuration

A representative experiment used settings similar to the following:

| Parameter                         |             Value |
| --------------------------------- | ----------------: |
| Framework                         |           PyTorch |
| Input resolution                  |         384 × 384 |
| Batch size                        |             16–64 |
| Training epochs                   |               1–6 |
| Backbone freeze period            |          2 epochs |
| Classification-head learning rate |          1 × 10⁻³ |
| Backbone learning rate            |          1 × 10⁻⁴ |
| Weight decay                      |          1 × 10⁻⁴ |
| EMA decay                         |             0.999 |
| Gradient clipping                 |               1.0 |
| GPU                               | NVIDIA H100 80 GB |

The exact configuration varied across experiments and architectures.

---

## Technical Challenges

### Class Imbalance

Medical imaging datasets often contain significantly more examples of common conditions than rare ones. This can cause a model to favor frequently occurring labels.

The training pipeline therefore required careful evaluation of model behavior across different disease categories rather than relying only on aggregate accuracy.

### High-Resolution Images

Chest X-rays contain small and subtle visual structures, making image resolution important. However, larger images substantially increase GPU-memory usage and training time.

We experimented with image resolution, batch size, and model architecture to balance image detail with computational efficiency.

### Multi-Model Experimentation

Different architectures required different preprocessing, classification heads, and optimization strategies. Maintaining a configurable pipeline allowed us to test several models without rewriting the complete training system.

### Compute and Job Management

Training multiple deep learning models required careful use of shared GPU resources. I used SLURM scripts, log files, checkpoints, and automated outputs to monitor and manage experiments on Caltech’s computing cluster.

---

## Technologies

### Machine Learning

* Python
* PyTorch
* Torchvision
* NumPy
* Pandas
* Scikit-learn

### Models

* DenseNet
* ResNet
* EfficientNet
* Vision Transformer
* Transfer learning
* Convolutional neural networks
* Attention-based vision models

### Infrastructure

* NVIDIA H100 GPUs
* CUDA
* Linux
* SLURM
* Git
* Python virtual environments

---

## Repository Structure

```text
.
├── data/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── models/
│   ├── densenet.py
│   ├── resnet.py
│   ├── efficientnet.py
│   └── vision_transformer.py
│
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
│
├── jobs/
│   └── training_job.slurm
│
├── outputs/
│   ├── checkpoints/
│   ├── logs/
│   └── submissions/
│
├── requirements.txt
└── README.md
```

> The structure above should be updated to match the organization of the final repository.

---

## Running the Project

### 1. Clone the Repository

```bash
git clone <repository-url>
cd <repository-name>
```

### 2. Create a Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train a Model

```bash
python train.py \
    --architecture densenet121 \
    --image-size 384 \
    --batch-size 32 \
    --epochs 6
```

### 5. Run Inference

```bash
python inference.py \
    --checkpoint <checkpoint-path> \
    --output submission.csv
```

The commands should be adjusted to match the final script names and command-line arguments used in the repository.

---

## Results

The project demonstrated that pretrained computer vision architectures can be adapted effectively for disease detection from chest X-ray images.

Our experiments showed that performance depended on several interacting factors:

* Architecture selection
* Input resolution
* Transfer-learning strategy
* Learning-rate configuration
* Number of training epochs
* GPU-memory constraints
* Class imbalance

DenseNet-based models provided a strong baseline, while experiments with EfficientNet and Vision Transformer architectures allowed us to investigate alternative accuracy-efficiency tradeoffs.

| Model           | Validation Metric | Notes                          |
| --------------- | ----------------: | ------------------------------ |
| DenseNet121     |    `[Add result]` | Strong convolutional baseline  |
| ResNet34        |    `[Add result]` | Lower computational complexity |
| ResNet50        |    `[Add result]` | Deeper residual architecture   |
| EfficientNet-B0 |    `[Add result]` | Efficient lightweight model    |
| EfficientNet-B3 |    `[Add result]` | Higher-capacity EfficientNet   |
| ViT-B/16        |    `[Add result]` | Transformer-based architecture |

---

## What I Learned

Through this project, I gained practical experience in:

* Developing deep learning models for medical images
* Designing reproducible machine learning experiments
* Adapting pretrained architectures to new classification tasks
* Training models on high-performance GPU clusters
* Debugging large-scale PyTorch pipelines
* Comparing convolutional and transformer-based vision models
* Managing the tradeoff between model performance and computational cost
* Collaborating on a team-based machine learning project

The project strengthened my interest in applying machine learning, computer vision, and scientific computing to clinically and scientifically meaningful problems.

---

## Team and Course

This project was completed as part of **CS 156b: Learning Systems** at the California Institute of Technology.

The complete system was developed collaboratively by the project team. My primary contribution centered on **deep learning model development, training-pipeline implementation, and experimental evaluation**. The team finished the course ninth place in the public leaderboard and sixth place in the private leaderboard which mean that out pipeline did not overfit to the training and test sets on the publicly available dataset.  

---

## Disclaimer

This project was completed for educational and research purposes. The models described here are not validated medical devices and should not be used for clinical diagnosis or medical decision-making.
