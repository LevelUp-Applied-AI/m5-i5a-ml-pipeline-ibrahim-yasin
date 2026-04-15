"""
Module 5 Week A — Integration: ML Evaluation Pipeline

Build a structured evaluation pipeline that compares 5 model
configurations using cross-validation with ColumnTransformer + Pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents"]

CATEGORICAL_FEATURES = ["gender", "contract_type", "internet_service",
                        "payment_method"]


def load_and_prepare(filepath="data/telecom_churn.csv"):
    """Load data and separate features from target.

    Returns:
        Tuple of (X, y) where X is a DataFrame of features
        and y is a Series of the target (churned).
    """
    df = pd.read_csv(filepath)
    df = df.drop(columns=["customer_id"])
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["churned"]
    return X, y


def build_preprocessor():
    """Build a ColumnTransformer for numeric and categorical features.

    Returns:
        ColumnTransformer that scales numeric features and
        one-hot encodes categorical features.
    """
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES)
        ]
    )
    return preprocessor


def define_models():
    """Define all model pipelines to evaluate.

    Each pipeline gets its own preprocessor instance to avoid shared state.

    Returns:
        Dictionary of {name: Pipeline}.
    """
    models = {
        "LogReg_default": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(
                C=1.0,
                random_state=42,
                max_iter=1000,
                class_weight="balanced"
            ))
        ]),

        "LogReg_L1": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(
                C=0.1,
                penalty="l1",
                solver="saga",
                random_state=42,
                max_iter=1000,
                class_weight="balanced"
            ))
        ]),

        "RidgeClassifier": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RidgeClassifier(
                    alpha=1.0,
              random_state=42,
            class_weight="balanced"

            ))
        ]),

        "Dummy_most_frequent": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", DummyClassifier(strategy="most_frequent"))
        ]),

        "Dummy_stratified": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", DummyClassifier(
                strategy="stratified",
                random_state=42
            ))
        ])
    }

    return models


def evaluate_models(models, X, y, cv=5, random_state=42):
    """Run cross-validation on all models and return results.

    Args:
        models: Dictionary of {name: Pipeline}.
        X: Feature DataFrame.
        y: Target Series.
        cv: Number of folds.
        random_state: Random seed.

    Returns:
        DataFrame with columns: model, accuracy_mean, accuracy_std,
        precision_mean, recall_mean, f1_mean.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    rows = []
    for name, pipeline in models.items():
        cv_results = cross_validate(pipeline, X, y, cv=skf, scoring=scoring)
        rows.append({
            "model": name,
            "accuracy_mean": cv_results["test_accuracy"].mean(),
            "accuracy_std": cv_results["test_accuracy"].std(),
            "precision_mean": cv_results["test_precision"].mean(),
            "recall_mean": cv_results["test_recall"].mean(),
            "f1_mean": cv_results["test_f1"].mean(),
        })

    return pd.DataFrame(rows)


def final_evaluation(pipeline, X_train, X_test, y_train, y_test):
    """Train a pipeline on full training data and evaluate on the held-out test set.

    Use this on the best model from Task 4 as a final sanity check — the
    test-set metrics should be close to the CV estimates if the model
    generalizes. If they diverge substantially, the CV estimates were
    optimistic and you should investigate.

    Args:
        pipeline: An unfitted sklearn Pipeline (one entry from define_models).
        X_train, X_test: Feature DataFrames (train and held-out test).
        y_train, y_test: Target Series (train and held-out test).

    Returns:
        Dictionary with keys: 'accuracy', 'precision', 'recall', 'f1'.
    """
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }


def recommend_model(results_df):
    """Print a recommendation based on the results.

    Args:
        results_df: DataFrame from evaluate_models.
    """
    print("\n=== Model Comparison Table (CV results) ===")
    print(results_df.to_string(index=False))
    print("\n=== Recommendation ===")
    


if __name__ == "__main__":
    data = load_and_prepare()
    if data is not None:
        X, y = data
        print(f"Data: {X.shape[0]} rows, {X.shape[1]} features")
        print(f"Churn rate: {y.mean():.2%}")

        # Create 80/20 train/test split. The test set is held out for the
        # final evaluation in Task 5 — do not use it during cross-validation.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

        models = define_models()
        if models:
            # Task 4: cross-validation on training data only
            results = evaluate_models(models, X_train, y_train)
            if results is not None:
                recommend_model(results)

                # Task 5: select the best non-dummy model by f1_mean,
                # then evaluate on the held-out test set.
                non_dummy = results[~results["model"].str.startswith("Dummy")]
                best_name = non_dummy.loc[non_dummy["f1_mean"].idxmax(), "model"]
                print(f"\nBest model (by CV f1): {best_name}")

                best_pipeline = define_models()[best_name]
                test_metrics = final_evaluation(
                    best_pipeline, X_train, X_test, y_train, y_test
                )
                print("\n=== Final Test-Set Evaluation ===")
                for metric, value in test_metrics.items():
                    cv_col = f"{metric}_mean"
                    if cv_col in results.columns:
                        cv_val = results.loc[
                            results["model"] == best_name, cv_col
                        ].values[0]
                        print(f"  {metric}: {value:.4f}  (CV mean: {cv_val:.4f})")
                    else:
                        print(f"  {metric}: {value:.4f}")

"""
Recommendation:
RidgeClassifier is the recommended model because it achieved the best cross-validation F1-score among the real models while maintaining strong recall on the churn class. Accuracy alone is not sufficient for this problem because the dataset is imbalanced, and the Dummy_most_frequent baseline achieved the highest accuracy by simply predicting the majority class while completely failing to detect churners. The recommended model trades some precision for better recall, which is appropriate because missing a churning customer is more costly than a false positive. It also clearly outperformed the stratified dummy baseline on F1, showing that it learned meaningful patterns beyond random guessing. The final test-set metrics were close to or slightly better than the CV estimates, which supports the reliability of the model selection process and suggests reasonable generalization to unseen data.
"""
