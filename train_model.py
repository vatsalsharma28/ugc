from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


FEATURES = [
    "Faculty_Student_Ratio",
    "Research_Papers_Per_Year",
    "Built_up_Area_SqM",
    "Lab_Equipment_Value",
    "Placement_Percentage",
]

TARGET = "Approval_Likelihood"  # Approved | Conditional | Rejected


@dataclass(frozen=True)
class Artifacts:
    pipeline: Pipeline
    label_encoder: LabelEncoder


def _make_synthetic_dataset(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Features (synthetic but shaped like institutional KPIs)
    faculty_student_ratio = rng.uniform(8, 35, size=n)  # lower is better
    research_papers = rng.poisson(lam=6.0, size=n)  # higher is better
    built_up_area = rng.normal(loc=11000, scale=3500, size=n).clip(2000, 30000)
    lab_equipment_value = rng.lognormal(mean=np.log(1.8e7), sigma=0.55, size=n).clip(1e6, 1.2e8)
    placement_pct = rng.normal(loc=68, scale=18, size=n).clip(0, 100)

    # A smooth latent score to generate labels (higher => more likely Approved).
    # This is NOT an AICTE rulebook; it's only for synthetic label creation.
    score = (
        2.0 * (1 - (faculty_student_ratio - 8) / (35 - 8))  # reward lower ratio
        + 1.2 * (research_papers / 20.0)
        + 1.0 * ((built_up_area - 2000) / (30000 - 2000))
        + 1.0 * ((np.log1p(lab_equipment_value) - np.log1p(1e6)) / (np.log1p(1.2e8) - np.log1p(1e6)))
        + 1.4 * (placement_pct / 100.0)
    )

    # Add noise so the model has to learn patterns, not perfect thresholds.
    score = score + rng.normal(0, 0.35, size=n)

    # Convert score into 3 classes.
    # Top band => Approved, middle => Conditional, bottom => Rejected.
    q1, q2 = np.quantile(score, [0.33, 0.70])
    y = np.where(score >= q2, "Approved", np.where(score >= q1, "Conditional", "Rejected"))

    df = pd.DataFrame(
        {
            "Faculty_Student_Ratio": faculty_student_ratio,
            "Research_Papers_Per_Year": research_papers.astype(float),
            "Built_up_Area_SqM": built_up_area,
            "Lab_Equipment_Value": lab_equipment_value,
            "Placement_Percentage": placement_pct,
            TARGET: y,
        }
    )
    return df


def train_random_forest(df: pd.DataFrame, seed: int = 42) -> Artifacts:
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    numeric_features = FEATURES
    pre = ColumnTransformer([("num", "passthrough", numeric_features)], remainder="drop")

    clf = RandomForestClassifier(
        n_estimators=400,
        random_state=seed,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
    )

    pipe = Pipeline([("pre", pre), ("rf", clf)])
    pipe.fit(X, y_enc)

    return Artifacts(pipeline=pipe, label_encoder=le)


def print_feature_importance(artifacts: Artifacts) -> pd.DataFrame:
    rf: RandomForestClassifier = artifacts.pipeline.named_steps["rf"]
    importances = rf.feature_importances_
    fi = pd.DataFrame({"feature": FEATURES, "importance": importances}).sort_values("importance", ascending=False)
    print("\nFeature Importances (higher = more influence):")
    print(fi.to_string(index=False))
    return fi


def main() -> int:
    parser = argparse.ArgumentParser(description="Train RandomForest on synthetic AICTE-style KPIs.")
    parser.add_argument("--n", type=int, default=1200, help="Number of synthetic rows")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save", type=str, default="artifacts.joblib", help="Path to save trained artifacts")
    args = parser.parse_args()

    df = _make_synthetic_dataset(n=args.n, seed=args.seed)
    train_df, test_df = train_test_split(df, test_size=0.25, random_state=args.seed, stratify=df[TARGET])

    artifacts = train_random_forest(train_df, seed=args.seed)

    # Quick sanity evaluation
    X_test = test_df[FEATURES].copy()
    y_test = artifacts.label_encoder.transform(test_df[TARGET])
    y_pred = artifacts.pipeline.predict(X_test)
    print("\nClassification report on holdout:")
    print(classification_report(y_test, y_pred, target_names=list(artifacts.label_encoder.classes_)))

    print_feature_importance(artifacts)

    dump({"pipeline": artifacts.pipeline, "label_encoder": artifacts.label_encoder, "features": FEATURES}, args.save)
    print(f"\nSaved model artifacts to: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

