# SPC5003 Machine Learning – Coding Repository

This repository contains my completed tutorial notebooks and four machine learning models each trained on synthetic data.

## Repository structure

```
spc5003/
├── tutorials/                     completed tutorial notebooks (1–3, 5–10)
├── models/
│   ├── utils.py                   shared helper functions used by all four notebooks
│   ├── 01_linear_regression.ipynb
│   ├── 02_logistic_regression.ipynb
│   ├── 03_mlp.ipynb
│   └── 04_cnn.ipynb
├── figures/                       plots saved by the model notebooks
├── summary.md                     results of each model
└── requirements.txt               Python libraries needed
```

## Dependencies

Python 3.11 with numpy, pandas, matplotlib, torch and jupyter (all listed in `requirements.txt`).

## Setup

```
git clone https://github.com/ap25185/spc5003.git
cd spc5003
python -m venv .venv
.venv\Scripts\Activate.ps1          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## How to run the models

Open any notebook in `models/` (in VS Code or with `jupyter notebook`), select the `.venv` kernel and click **Run All**. Each notebook runs on its own in under a minute and saves its plots to `figures/`. All random seeds are fixed, so the results are the same every time.

| Notebook | Model | Synthetic data | Trained with |
|---|---|---|---|
| 01 | Linear regression | Predicts a basketball player's points per game from minutes played, shots attempted and free throw % | NumPy, gradient descent by hand |
| 02 | Logistic regression | Predicts whether a shot is made from shot distance and distance to the nearest defender | NumPy, gradient descent by hand |
| 03 | Multilayer perceptron | Predicts the court zone of a shot from its position | PyTorch, Adam |
| 04 | Convolutional neural network | Classifies 28x28 images as circles or squares or triangles | PyTorch, Adam |

## How the code works

Every notebook follows the same procedure, it creates synthetic data then splits it into 60% training, 20% validation and 20% test. Then sets up the model and cost function and trains with gradient descent and we then plot the training and validation cost curves and evaluate the test set. utils.py contains code shared between notebooks such as train_val_test_split shuffles and splits the data, StandardScaler scales features using the training set only, confusion_matrix and precision_recall for evaluation, plot_curves for cost and accuracy and train_torch_model for batch training loop for the PyTorch models. Linear and logistic regression are NumPy classes with predict, cost, gradients and fit methods. The MLP and CNN are built with nn.Sequential in PyTorch.

## Use of AI tools

I used AI to explain concepts which I didn't understand, help set up the repository structure and dataset and help debug errors which I couldn't figure out myself, I had it explain to me what I did wrong and tell me what the correct approach was. I also used it to scaffold the assignments since I was a bit confused on what to do. 