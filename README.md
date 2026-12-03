# cmp6202-coursework

# Spambase Email Classification

This project uses machine learning to classify emails as spam or non-spam. It includes exploratory data analysis, preprocessing demonstrations, cross-validation, hyperparameter tuning and model evaluation.

## Project files

| File | Purpose |
|---|---|
| `Coursework(1).ipynb` | Main notebook containing the analysis and models |
| `datasets/spambase.csv` | Dataset loaded by the notebook |
| `datasets/spambase/spambase.names` | Original feature definitions |
| `datasets/spambase/spambase.DOCUMENTATION` | Original dataset documentation |
| `datasets/spambase/spambase.data` | Original data without column headers |

Extract the uploaded dataset ZIP before using the files. The included `iris.csv` is separate laboratory data and is not required for this project.

## Requirements

Run the notebook in Google Colab using a standard CPU runtime. A GPU is not required.

The notebook uses pandas, NumPy, Matplotlib, Seaborn, scikit-learn and imbalanced-learn.

## Connect the files in Google Colab

1. Download `Coursework(1).ipynb` and the dataset files from this repository.
2. In Google Drive, create the following folder:

   `MyDrive/Colab Notebooks/CMP6202 AI/`

3. Upload the extracted `datasets` folder into that folder. Confirm that the CSV is located at:

   `MyDrive/Colab Notebooks/CMP6202 AI/datasets/spambase.csv`

4. Open [Google Colab](https://colab.research.google.com/), select **File → Upload notebook**, and upload `Coursework(1).ipynb`.

The notebook accesses the CSV through Google Drive. Opening the notebook from GitHub does not automatically connect the repository’s dataset files.

## Install dependencies and import Seaborn

Add this code cell at the beginning of the notebook and run it:

```python
%pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

Add this line to the existing imports cell:

```python
import seaborn as sns
```

This import is required by the notebook’s plotting cells.

## Mount Google Drive and load the dataset

Run the existing Drive connection cell and approve access to your Google account:

```python
from google.colab import drive

drive.mount("/content/drive")
```

The notebook uses the following path:

```python
DATA_PATH = "/content/drive/MyDrive/Colab Notebooks/CMP6202 AI/datasets/"

df = pd.read_csv(DATA_PATH + "spambase.csv")

print(df.shape)
df.head()
```

The initial shape should be `(4601, 58)`. The target column is `spam`, where `0` means non-spam and `1` means spam.

If you store the dataset somewhere else, change `DATA_PATH` to match that folder. Keep the trailing `/`.

## Run the models

After installing dependencies, select **Runtime → Run all** and complete the Google Drive authorisation when prompted.

Run the cells in order. Later cells depend on variables and fitted models created earlier.

The notebook:

1. Loads and explores the dataset.
2. Checks missing values, duplicates and invalid values.
3. Creates the `contains_address` feature.
4. Splits the data into 80% training and 20% testing.
5. Demonstrates scaling, SMOTE and Tomek Links.
6. Compares a dummy baseline, Gaussian Naive Bayes, a Decision Tree and a Random Forest using five-fold stratified cross-validation.
7. Runs grid search and randomised search.
8. Evaluates the default and grid-selected forests on the test set.
9. Displays evaluation metrics, a confusion matrix, ROC-AUC and feature importances.

The model comparisons use the original training data. The scaled and resampled datasets are preprocessing demonstrations.

Parameter searches may take several minutes. Leave each cell running until it finishes.

## Results and limitations

In the saved run, the default Random Forest achieved approximately 94.7% test accuracy, compared with 93.2% for the grid-selected forest.

The notebook identified 391 duplicate rows and retained them. Overlap between training and test records was not checked, which may affect the reliability of the reported performance.

## Troubleshooting

- **`df` is not defined** — run the dataset-loading cell first.
- **`sns` is not defined** — run `import seaborn as sns`.
- **File not found** — check the Drive connection, folder path and CSV filename.
- **Runtime restarted** — reconnect Google Drive and rerun the notebook from the beginning.

## Dataset attribution

Hopkins, M., Reeber, E., Forman, G. and Suermondt, J. (1999). *Spambase*. UCI Machine Learning Repository.

The dataset is licensed under CC BY 4.0.

https://doi.org/10.24432/C53G6X
