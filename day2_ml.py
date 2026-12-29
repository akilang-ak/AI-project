
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error,
    r2_score, silhouette_score
)

warnings.filterwarnings("ignore")
np.random.seed(42)

BASE = os.getcwd()

DATA = os.path.join(BASE, "data", "processed")
CHURN_DIR = os.path.join(BASE, "ml", "models", "churn")
REVENUE_DIR = os.path.join(BASE, "ml", "models", "revenue")
SEGMENT_DIR = os.path.join(BASE, "ml", "models", "segmentation")
CHART_DIR = os.path.join(BASE, "outputs", "charts")
REPORT_DIR = os.path.join(BASE, "outputs", "reports")

for folder in [CHURN_DIR, REVENUE_DIR, SEGMENT_DIR,CHART_DIR, REPORT_DIR]:
    os.makedirs(folder, exist_ok=True)


def load_data():
    print("\n1. LOADING DAY 1 DATA")

    customers = pd.read_csv(os.path.join(DATA, "customers_cleaned.csv"))

    sales = pd.read_csv(os.path.join(DATA, "sales_cleaned.csv"))

    required_customer = ["customer_id", "age", "city", "tenure_months"]
    required_sales = ["customer_id", "revenue", "sale_date"]

    for col in required_customer:
        if col not in customers.columns:
            raise ValueError(f"Missing customer column: {col}")

    for col in required_sales:
        if col not in sales.columns:
            raise ValueError(f"Missing sales column: {col}")

    customers = customers.drop_duplicates("customer_id").copy()
    sales["revenue"] = pd.to_numeric(sales["revenue"], errors="coerce")
    sales["revenue"] = sales["revenue"].fillna(0)

    print("Customers:", len(customers))
    print("Sales:", len(sales))

    return customers, sales


def prepare_features(customers, sales):
    print("\n2. CUSTOMER FEATURE ENGINEERING")

    sales["sale_date"] = pd.to_datetime(sales["sale_date"], errors="coerce")

    sales_summary = sales.groupby("customer_id").agg(
        total_revenue=("revenue", "sum"),
        purchase_count=("sale_id", "count"),
        average_order_value=("revenue", "mean")
    ).reset_index()

    df = customers.merge(sales_summary,on="customer_id",how="left")

    df["total_revenue"] = df["total_revenue"].fillna(0)
    df["purchase_count"] = df["purchase_count"].fillna(0)
    df["average_order_value"] = df["average_order_value"].fillna(0)

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")

    df["age"] = df["age"].fillna(df["age"].median())
    df["tenure_months"] = df["tenure_months"].fillna(0)

    
    risk = (0.55- 0.025 * df["purchase_count"]- 0.006 * df["tenure_months"])

    probability = np.clip(risk, 0.10, 0.90)
    df["churn"] = (np.random.random(len(df)) < probability).astype(int)

    df.to_csv(os.path.join(DATA, "customer_features.csv"),index=False)

    print("Feature engineering completed.")
    print("Simulated churn labels created.")
    print(df["churn"].value_counts().to_string())

    return df


def make_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()

    transformers = []

    if numeric:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", numeric_pipeline, numeric))

    if categorical:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("cat", categorical_pipeline, categorical))

    return ColumnTransformer(transformers)


def churn_prediction(df):
    print("\n3. CUSTOMER CHURN PREDICTION")


    excluded = [
        "churn", "customer_id", "name", "join_date",
        "total_revenue", "average_order_value",
        "api_city", "api_company"
    ]

    X = df.drop(columns=[c for c in excluded if c in df.columns])
    y = df["churn"]

    if y.nunique() < 2 or y.value_counts().min() < 3:
        raise ValueError(
            "Not enough examples in both churn classes. "
            "Use more customer records."
        )

    X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.25,random_state=42,stratify=y)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),

        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),

        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42,
            class_weight="balanced")
    }

    results = []
    best_model = None
    best_f1 = -1

    for name, model in models.items():
        print("\nTraining:", name)

        pipeline = Pipeline([
            ("preprocessor", make_preprocessor(X_train)),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, zero_division=0)

        try:
            auc = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
        except Exception:
            auc = 0.0

        print("Accuracy:", round(accuracy, 3))
        print("F1 Score:", round(f1, 3))
        print("ROC-AUC:", round(auc, 3))

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "F1": f1,
            "ROC_AUC": auc
        })

        if f1 > best_f1:
            best_f1 = f1
            best_model = pipeline

    print("\nTuning Random Forest using GridSearchCV...")

    rf_pipeline = Pipeline([
        ("preprocessor", make_preprocessor(X_train)),
        ("model", RandomForestClassifier(
            random_state=42,
            class_weight="balanced"
        ))
    ])

    parameters = {
        "model__n_estimators": [100, 150],
        "model__max_depth": [3, 5, None]
    }

    search = GridSearchCV(rf_pipeline,parameters,cv=3,scoring="f1",n_jobs=-1)

    search.fit(X_train, y_train)

    tuned_predictions = search.predict(X_test)
    tuned_f1 = f1_score(y_test, tuned_predictions, zero_division=0)

    print("Best parameters:", search.best_params_)
    print("Tuned F1:", round(tuned_f1, 3))

    results.append({
        "Model": "Tuned Random Forest",
        "Accuracy": accuracy_score(y_test, tuned_predictions),
        "F1": tuned_f1,
        "ROC_AUC": roc_auc_score(
            y_test, search.predict_proba(X_test)[:, 1]
        )
    })

    if tuned_f1 > best_f1:
        best_model = search.best_estimator_
        best_predictions = tuned_predictions
    else:
        best_predictions = best_model.predict(X_test)

    joblib.dump(best_model,os.path.join(CHURN_DIR, "best_churn_model.pkl"))

    pd.DataFrame(results).to_csv(os.path.join(REPORT_DIR, "churn_model_comparison.csv"),index=False)

    print("\nClassification Report:")
    print(classification_report(y_test, best_predictions, zero_division=0))

    matrix = confusion_matrix(y_test, best_predictions)

    plt.figure(figsize=(6, 4))
    plt.imshow(matrix)
    plt.title("Customer Churn Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(
        os.path.join(CHART_DIR, "06_churn_confusion_matrix.png")
    )
    plt.close()

    return best_model

def revenue_prediction(df):
    print("\n4. CUSTOMER REVENUE PREDICTION")

    excluded = [
        "customer_id", "name", "join_date",
        "total_revenue", "churn",
        "api_city", "api_company"
    ]

    X = df.drop(columns=[c for c in excluded if c in df.columns])
    y = df["total_revenue"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0)
    }

    results = []
    best_model = None
    best_score = -float("inf")

    for name, model in models.items():
        pipeline = Pipeline([
            ("preprocessor", make_preprocessor(X_train)),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        print("\n", name)
        print("MAE:", round(mae, 2))
        print("RMSE:", round(rmse, 2))
        print("R2:", round(r2, 3))

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        if r2 > best_score:
            best_score = r2
            best_model = pipeline

    joblib.dump(best_model,os.path.join(REVENUE_DIR, "best_revenue_model.pkl"))

    pd.DataFrame(results).to_csv(os.path.join(REPORT_DIR, "revenue_model_comparison.csv"),index=False)

    predictions = best_model.predict(X_test)

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, predictions)
    plt.xlabel("Actual Revenue")
    plt.ylabel("Predicted Revenue")
    plt.title("Revenue Prediction")
    plt.tight_layout()
    plt.savefig(
        os.path.join(CHART_DIR, "07_revenue_prediction.png")
    )
    plt.close()

    return best_model


def customer_segmentation(df):
    print("\n5. CUSTOMER SEGMENTATION")

    features = [
        "age",
        "tenure_months",
        "purchase_count",
        "total_revenue",
        "average_order_value"
    ]

    X = df[features].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    scaler = StandardScaler()
    scaled = scaler.fit_transform(X)

    max_k = min(8, len(df) - 1)
    if max_k < 2:
        raise ValueError("Need at least 3 customers for segmentation.")

    scores = []
    candidates = []

    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k,random_state=42,n_init=10)
        labels = model.fit_predict(scaled)
        score = silhouette_score(scaled, labels)

        scores.append((k, score))
        candidates.append((score, model))

        print(f"K={k}, Silhouette={score:.3f}")

    best_score, best_model = max(candidates, key=lambda item: item[0])

    df["segment"] = best_model.labels_

    joblib.dump(scaler,os.path.join(SEGMENT_DIR, "segment_scaler.pkl"))

    joblib.dump(best_model,os.path.join(SEGMENT_DIR, "kmeans_model.pkl"))

    df.to_csv(os.path.join(DATA, "customer_segments.csv"),index=False)

    summary = df.groupby("segment").agg(
        customers=("customer_id", "count"),
        average_age=("age", "mean"),
        average_revenue=("total_revenue", "mean"),
        average_purchases=("purchase_count", "mean")
    ).round(2)

    summary.to_csv(os.path.join(REPORT_DIR, "segment_summary.csv"))

    plt.figure(figsize=(7, 5))
    plt.plot(
        [x[0] for x in scores],
        [x[1] for x in scores],
        marker="o"
    )
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.title("K-Means Customer Segmentation")
    plt.tight_layout()
    plt.savefig(
        os.path.join(CHART_DIR, "08_kmeans_elbow.png")
    )
    plt.close()

    print("\nBest number of segments:", best_model.n_clusters)
    print(summary)

    return summary


def main():
    print("=" * 60)
    print("ENTERPRISE AI CUSTOMER INTELLIGENCE PLATFORM")
    print("DAY 2 - MACHINE LEARNING")
    print("=" * 60)

    customers, sales = load_data()

    df = prepare_features(customers, sales)

    churn_model = churn_prediction(df)

    revenue_model = revenue_prediction(df)

    summary = customer_segmentation(df)

    report_path = os.path.join(REPORT_DIR, "day2_ml_report.txt")

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("DAY 2 MACHINE LEARNING REPORT\n")
        file.write("=" * 40 + "\n")
        file.write(f"Customers: {len(df)}\n")
        file.write(
            "Churn labels: SIMULATED - not historical ground truth\n"
        )
        file.write(f"Segments: {len(summary)}\n")
        file.write("Churn model and revenue model saved.\n")

    print("\n" + "=" * 60)
    print("DAY 2 COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print("Models saved in ml/models/")
    print("Charts saved in outputs/charts/")
    print("Reports saved in outputs/reports/")


if __name__ == "__main__":
    main()
