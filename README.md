# Supervised Learning - Classification Models

This project explores classification algorithms on the Iris flower dataset using Python and scikit-learn.

## Models Used

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes (Gaussian)

## Dataset

The [Iris dataset](https://www.kaggle.com/datasets/uciml/iris) contains 150 samples of iris flowers with 4 features:

| Feature | Description |
|---|---|
| SepalLengthCm | Sepal length in cm |
| SepalWidthCm | Sepal width in cm |
| PetalLengthCm | Petal length in cm |
| PetalWidthCm | Petal width in cm |

Target: `Species` — 3 classes (Iris-setosa, Iris-versicolor, Iris-virginica), encoded as 0, 1, 2.

## Project Structure

```
├── iris_flower.ipynb       # Main notebook comparing all 3 models
├── Iris hw/
│   └── iris hw.ipynb       # Homework notebook with scaled KNN
├── Iris.csv                # Dataset
├── model.ipynb             # Additional model experiments
└── Classification Metrics (Notes).pdf
```

## Results

### iris hw.ipynb (80/20 split, Id column dropped, KNN scaled)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 1.00 | 1.00 | 1.00 | 1.00 |
| KNN (k=5) | 1.00 | 1.00 | 1.00 | 1.00 |
| Naive Bayes | 1.00 | 1.00 | 1.00 | 1.00 |

> Perfect scores are expected on this dataset with a proper 80/20 split — Iris is a clean, well-separated dataset.

## Setup

```bash
pip install pandas scikit-learn seaborn jupyter
jupyter notebook
```

## Key Concepts Covered

- Label Encoding for categorical targets
- Train/test split
- Feature scaling with `StandardScaler` (important for KNN)
- Evaluation metrics: accuracy, precision, recall, F1-score, confusion matrix
