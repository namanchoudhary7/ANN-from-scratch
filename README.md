# Neural Network From Scratch (NumPy)

Implementation of a fully connected neural network **from scratch using NumPy** for MNIST handwritten digit classification.

This project builds the entire training pipeline **without using deep learning frameworks** like PyTorch or TensorFlow, implementing:

* Forward propagation
* Backpropagation using the chain rule
* Softmax + cross-entropy loss
* Mini-batch gradient descent
* Model evaluation and error analysis

The goal of this project is to understand the **mathematical and computational foundations of neural networks**.

---

# Dataset

Dataset used: **MNIST Handwritten Digits**

* **70,000 grayscale images**
* Image size: **28 × 28**
* **10 classes (digits 0–9)**

Dataset is loaded using `sklearn.datasets.fetch_openml`.

### Preprocessing steps

1. Normalize pixel values to `[0,1]`
2. Flatten images into **784-dimensional vectors**
3. Convert labels to **one-hot encoding**

---

# Model Architecture

The neural network is a **fully connected feedforward network**.

```
Input Layer        : 784 neurons
Hidden Layer 1     : 128 neurons (ReLU)
Hidden Layer 2     : 64 neurons (ReLU)
Output Layer       : 10 neurons (Softmax)
```

Architecture diagram:

```
Input (784)
   │
Dense (128) + ReLU
   │
Dense (64) + ReLU
   │
Dense (10) + Softmax
```

---

# Key Implementations

## Activation Functions

### ReLU

```
ReLU(x) = max(0, x)
```

Used in hidden layers to introduce non-linearity.

---

## Softmax

Converts logits into probability distribution.

```
softmax(z_i) = exp(z_i) / Σ exp(z_j)
```

Ensures output probabilities sum to **1**.

---

## Cross Entropy Loss

Loss function for multi-class classification.

```
L = − Σ y log(ŷ)
```

Where:

* `y` = true one-hot label
* `ŷ` = predicted probability

---

## Backpropagation

Gradients are derived manually using the chain rule.

Key simplification:

```
dZ = ŷ − y
```

Weight gradients:

```
dW = Aᵀ dZ
```

Bias gradients:

```
db = Σ dZ
```

---

# Training Configuration

| Parameter  | Value            |
| ---------- | ---------------- |
| Epochs     | 20               |
| Batch Size | 64               |
| Optimizer  | Gradient Descent |

---

# Results

## Baseline Model

Configuration:

```
epochs = 20
learning_rate = 0.01
batch_size = 64
```

Results:

```
Train Accuracy : 94.47%
Test Accuracy  : 93.69%
```

---

# Confusion Matrix

Model performance across digit classes.

![Confusion Matrix](results/confusion_matrix.png)

Total misclassified samples:

```
631 / 10000
```

Most errors occur between visually similar digits such as **5 and 3**, or **9 and 4**.

---

# Experiment 1 — Learning Rate

Different learning rates were tested to study convergence behavior.

| Learning Rate | Train Accuracy | Test Accuracy |
| ------------- | -------------- | ------------- |
| 0.001         | 10.88%         | 11.52%        |
| 0.01          | 94.47%         | 93.69%        |
| 0.1           | 99.83%         | 97.26%        |

Observation:

* **Low learning rate** → extremely slow training
* **Moderate learning rate** → stable convergence
* **High learning rate** → fastest convergence

Best result:

```
Test Accuracy = 97.26%
```

---

# Experiment 2 — Larger Network

Architecture increased to:

```
784 → 256 → 128 → 10
```

Training results:

| Epochs | Train Accuracy | Test Accuracy |
| ------ | -------------- | ------------- |
| 20     | 95.04%         | 94.42%        |
| 40     | 97.66%         | 96.42%        |

Observation:

Increasing network capacity improves training performance but provides **diminishing gains on test accuracy**.

---

# Training Curve

Example training loss curve:

![Training Curve](results/loss_curve.png)

Loss decreases steadily across epochs, indicating **stable gradient descent optimization**.

---

# Project Structure

```
neural-network-from-scratch
│
├ notebooks
│   └ mnist_nn_from_scratch.ipynb
│
├ results
│   ├ confusion_matrix.png
│   └ loss_curve.png
│
├ README.md
├ pyproject.toml
└ .gitignore
```

---

# How to Run

Install dependencies using **uv**:

```
uv sync
```

Launch the notebook:

```
jupyter notebook
```

Run the notebook:

```
notebooks/mnist_nn_from_scratch.ipynb
```

---

# Key Learning Outcomes

This project demonstrates:

* Implementing neural networks **without deep learning frameworks**
* Deriving and implementing **backpropagation**
* Understanding gradient descent and optimization
* Evaluating model performance using confusion matrices
* Experimenting with learning rate and model capacity

---

# Future Improvements

Possible extensions:

* Implement **Adam optimizer**
* Add **dropout regularization**
* Implement **convolutional neural networks**
* Add **GPU acceleration**

---

# Author

Naman Choudhary
B.Tech Computer Science and Engineering
Indian Institute of Information Technology, Nagpur
