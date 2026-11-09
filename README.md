# <div align="center">Least Squares Based Supervised Classification</div>
### <div align="center"> ECE 174 Mini Project, Fall 2026 (Prof. Piya Pal) </div>
#### <div align="center"> Developed by Evan Chou </div>

## Abstract

Many applications of linear algebra and optimization are in machine learning, where we perform matrix operations and other linear algebra techniques to optimize a predictive model on a dataset in the form of tensors and vectors. In this project, we explore one of the supervised classification models called linear regression, and how we can use least squares optimization to train and fit linear regression models for multiple labels and classes in a given dataset.

## Directory

```
mini_project_1/
├── README.md
├── main.ipynb                      # Main notebook: training and evaluation of classifiers
├── visualizations.ipynb            # Plots and figures
├── mnist.mat                       # MNIST dataset
├── models/
│   ├── binary_classifier.py        # Binary_Classifier (least squares)
│   ├── one_vs_all_classifier.py    # One_Vs_All_Classifier (multi-class)
│   └── one_vs_one_classifier.py    # One_Vs_One_Classifier (multi-class)
└── utils/
    ├── activation_functions.py     # identity, sigmoid, sinusoidal, relu
    ├── data.py                     # Dataset import, normalization, bounded noise
    ├── feature_mapping.py          # Random_Feature_Map
    └── metrics.py                  # Error count, error rate, confusion matrix
```

## Acknowledgements

Developed and completed as part of ECE 174: Linear and Non-Linear Optimization with Applications. I verify that there is no usage of AI in any part of this project, and that all work is of my own thoughts and developmental perspectives.
