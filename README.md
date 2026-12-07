# Iris Flower Classification
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Muc-Off/CSE303-Mini-Project-Iris/blob/main/CSE303_Mini_Project_Iris.ipynb)

**CSE303 – Statistics for Data Science (Fall 2026), Mini Project**</br>
Topic: Statistical Data Analysis and Predictive Modeling with Tabular Data

Instructor: Rafi Hassan Chowdhury, Lecturer,Department of CSE, East West University

## Team

| Member | Name | Student ID | Contribution (notebook cells) |
| :--- | :--- | :--- | :--- |
| 1 | Tasbihun Nuhat | 2024-3-60-542 | Data loading, shape and info, missing/duplicate check, summary statistics, species-wise mean, class balance chart, Logistic Regression and KNN |
| 2 | Samin Jawad | 2024-3-60-544 | Feature histograms, scatter plot, stratified 80/20 split, `StandardScaler`, results table, accuracy chart, Naive Bayes and SVM |
| 3 | Tahseen Ahmed | 2024-3-60-243 | Validation split, Decision Tree tuning, depth plot, best depth, Random Forest tuning, best setting, Decision Tree and Random Forest |
| 4 | Rageeb Yasar | 2024-3-60-549 | Library imports, model selection, final training (with baseline), confusion matrices, selected-model evaluation, error analysis, Baseline |

Each member owns 6 code cells. The IEEE report, slides and this documentation are shared work.

## Problem

Predict the species of an Iris flower (*setosa*, *versicolor* or *virginica*) from four measurements. This is a multiclass classification task.

## Dataset

- **Source:** the Iris dataset, loaded with `sklearn.datasets.load_iris` ([scikit-learn documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset)). No CSV file is needed and nothing has to be downloaded by hand.
- **Original data:** R. A. Fisher (1936); also available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris).
- **Samples:** 150 (50 per species, so the classes are balanced)
- **Features (numerical, cm):** sepal length, sepal width, petal length, petal width
- **Target:** species
- **Data quality:** no missing values, 1 duplicate row (kept, because different flowers can have the same measurements)

## Method (short)

1. EDA: missing values, class balance, summary statistics, histograms, petal scatter plot.
2. One stratified 80/20 split with `random_state=42` (120 training, 30 test samples).
3. `StandardScaler` is fitted on the training data only (no data leakage). It is used for Logistic Regression, KNN and SVM.
4. Baseline: `DummyClassifier(strategy="most_frequent")`, which always predicts the most frequent training class.
5. Models: Logistic Regression, KNN, Decision Tree, Random Forest, Gaussian Naive Bayes, SVM.
6. Tuning uses only the training set: it is split 75/25 into fitting and validation parts. Decision Tree `max_depth` and Random Forest `n_estimators` and `max_depth` are chosen with validation F1. The final model (Random Forest) was selected before looking at the test set.
7. Final evaluation on the held-out test set. Precision, recall and F1-score use the **weighted** average.

## Results (test set, 30 samples)

| Model | Accuracy | Precision | Recall | F1-score |
| :--- | ---: | ---: | ---: | ---: |
| Baseline | 0.3333 | 0.1111 | 0.3333 | 0.1667 |
| Logistic Regression | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| KNN | 0.9333 | 0.9444 | 0.9333 | 0.9327 |
| Decision Tree | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| Random Forest (selected) | 0.9667 | 0.9697 | 0.9667 | 0.9666 |
| Naive Bayes | 0.9667 | 0.9697 | 0.9667 | 0.9666 |
| SVM | 0.9667 | 0.9697 | 0.9667 | 0.9666 |

All models are far better than the baseline. The selected Random Forest made one error on the test set (a versicolor flower predicted as virginica), so one mistake changes accuracy by about 3.33%.

## Repository structure

```
.
├── CSE303_Mini_Project_Iris.ipynb   # main notebook (all code, tables, plots, interpretations)
├── generate_outputs.py              # re-creates the files in outputs/
├── requirements.txt                 # Python libraries
├── README.md
└── outputs/
    ├── figures/                     # saved plots (PNG)
    └── tables/                      # saved tables (CSV)
```

## How to reproduce

**Option 1: Google Colab (easiest)**
1. Open [Google Colab](https://colab.research.google.com) and choose File > Upload notebook.
2. Upload `CSE303_Mini_Project_Iris.ipynb`.
3. Click Runtime > Run all. All tables and plots appear in the notebook.

**Option 2: Local computer**
```bash
git clone https://github.com/Muc-Off/CSE303-Mini-Project-Iris.git
cd CSE303-Mini-Project-Iris
pip install -r requirements.txt
jupyter notebook CSE303_Mini_Project_Iris.ipynb   # then Run > Run All Cells

```

**Save the tables and plots as files (optional)**
```bash
python generate_outputs.py
```
This runs every code cell of the notebook and writes the figures and tables into `outputs/`.

The split uses a fixed seed (`random_state=42`), so the numbers above are reproducible. Tested with Python 3.13, scikit-learn 1.9, pandas 3.0 and matplotlib 3.11. Other recent versions should give the same results.

## Limitations

- Small dataset: 150 samples, only 30 for testing.
- The validation set is also small, so several settings gave tied scores.
- Results come from a single split and may change with another split.
- Iris is an easy, well-known dataset, so these scores may not carry over to harder problems.

## References

1. R. A. Fisher, "The use of multiple measurements in taxonomic problems," *Annals of Eugenics*, vol. 7, no. 2, pp. 179-188, 1936.
2. UCI Machine Learning Repository, Iris dataset: https://archive.ics.uci.edu/dataset/53/iris
3. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825-2830, 2011.
