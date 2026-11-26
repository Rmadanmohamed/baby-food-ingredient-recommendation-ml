# Baby Food Ingredient Recommendation ML

## Overview and problem statement

Explore prediction of a food-ingredient quality label from nutritional features with classical and tabular neural models. This is a set of experiments, not a clinical infant-feeding recommender.

## Technology stack and prerequisites

Python 3 and a notebook runtime are required (exact version unspecified). [requirements.txt](requirements.txt) declares matplotlib, numpy, pandas, pytorch-tabnet, scikit-learn, seaborn, torch, xgboost; all versions are unpinned. Additional packages used in notebook sections: imbalanced-learn, sweetviz, openpyxl. Local Jupyter must be installed separately. A GPU may accelerate neural network experiments but is not a confirmed requirement.

## Project structure

- [baby-food-feature-selection.ipynb](notebooks/baby-food-feature-selection.ipynb) — notebook source.
- [baby-food-ingredients-classification.ipynb](notebooks/baby-food-ingredients-classification.ipynb) — notebook source.
- [decision-tree-hyperparameter-tuning.ipynb](notebooks/decision-tree-hyperparameter-tuning.ipynb) — notebook source.
- [tabnet-tabtransformer-recommendation-modeling.ipynb](notebooks/tabnet-tabtransformer-recommendation-modeling.ipynb) — notebook source.
- [requirements.txt](requirements.txt) — dependencies.
- [LICENSE](LICENSE) — repository license, separate from dataset rights.

## Dataset and preprocessing

Supply `food_Ingredients.csv` and `food_Ingredients - Copy.csv`; the feature-selection notebook refers to `/kaggle/input/babies-food-ingredients/food_Ingredients.csv`, and others to `/content/`. The target is `quality`; nutrient columns are predictors. Dataset provenance and license are not verified. The notebooks include column removal, scaling, imputation and feature selection (`SelectKBest`, 15 features).

## Models and workflow

Feature selection uses a regression pipeline with a 20% holdout (seed 10). Classification includes KNN, random forest and histogram gradient boosting with a 25% holdout (seed 99). Decision tree tuning uses randomized search; a final tree specifies depth 5, Gini, minimum leaf size 6 and maximum 30 features. Deep-learning sections use TabNet and a custom PyTorch FTTransformer, with a feature tokenizer, training/validation loop and early stopping. CPU PyTorch is explicitly installed in one cell.

## Installation and execution

```bash
git clone https://github.com/Rmadanmohamed/baby-food-ingredient-recommendation-ml.git
cd baby-food-ingredient-recommendation-ml
python -m venv .venv
```

Activate with `source .venv/bin/activate` (Linux/macOS) or `.venv\Scripts\Activate.ps1` (Windows PowerShell).

```bash
python -m pip install -r requirements.txt
python -m pip install jupyter imbalanced-learn sweetviz openpyxl
jupyter notebook notebooks/baby-food-feature-selection.ipynb
```

Alternatively, open the notebooks in Google Colab or the original Kaggle environment where applicable. For local execution, adjust environment-specific data paths in a local working copy. Exact compatible dependency versions and an end-to-end run have not been verified.

## Environment variables

No environment variables are required by the reviewed notebook sections. Dataset paths and model options are defined in cells.

## Usage, results and limitations

Run each notebook independently using its expected dataset; the transformer accepts a Colab upload and can prompt for the target column. Reports include accuracy, confusion matrices and classification reports; no numeric results are saved. The classification notebook contains a pickle-based prediction section, so only load trusted artifacts. Do not interpret quality labels as medically validated nutrition recommendations; infant feeding requires professional guidance.

## Testing and validation

No automated test suite is included. Run relevant cells with the required data and inspect generated evaluation outputs. No training or tests were executed in this documentation audit.

## Screenshots and demo

No standalone screenshots or verified live demo are included. Generate relevant charts by running the notebooks.

## Author

**Ramadan Mohamed Hassan** — AI Engineer | AI Researcher | AI Automation | LLM & RAG Systems | Machine Learning

[Portfolio](https://ramadan-ai-portfolio.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/ramadan-mohamed-89085a366/) · [GitHub](https://github.com/Rmadanmohamed) · [Email](mailto:ramadanmohameddd3@gmail.com)
