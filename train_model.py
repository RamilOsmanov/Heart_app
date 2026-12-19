"""Train the Team 7 CardioML logistic regression and save it as model.joblib.

This is the preprocessing + model from the combined notebook (sections 3.8, 8, 10.2):
  * stratified 80/20 split, random_state=42  (242 train / 61 test)
  * log1p -> StandardScaler : oldpeak, chol
  * StandardScaler          : age, trestbps, thalach
  * mode imputation -> StandardScaler : ca
  * mode imputation -> one-hot        : cp, restecg, slope, thal
  * sex, fbs, exang pass through      -> 22 model columns
  * LogisticRegression(max_iter=1000, random_state=42)

Run once:  python train_model.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

df = pd.read_csv("processed.cleveland.data", header=None, names=COLUMNS, na_values="?")
assert df.shape == (303, 14)
df["target"] = (df["num"] > 0).astype(int)          # num 1-4 -> disease (1)

X = df.drop(columns=["num", "target"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

log_cols = ["oldpeak", "chol"]
std_cols = ["age", "trestbps", "thalach"]
ord_cols = ["ca"]
ohe_cols = ["cp", "restecg", "slope", "thal"]
bin_cols = ["sex", "fbs", "exang"]

preprocessor = ColumnTransformer(
    transformers=[
        ("log_scale", Pipeline([
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler())]), log_cols),
        ("num", StandardScaler(), std_cols),
        ("ord", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("scale", StandardScaler())]), ord_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), ohe_cols),
        ("bin", "passthrough", bin_cols),
    ],
    verbose_feature_names_out=False,
)
preprocessor.set_output(transform="pandas")

model = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
])
model.fit(X_train, y_train)

# ---- sanity checks against the notebook ----
pred = model.predict(X_test)
print("columns after preprocessing:", model.named_steps["prep"].transform(X_test).shape[1])
print(classification_report(y_test, pred, target_names=["No disease", "Disease"], digits=3))
print("confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(y_test, pred))
names = model.named_steps["prep"].get_feature_names_out()
coef = pd.Series(model.named_steps["model"].coef_[0], index=names)
print("largest coefficients:\n", coef.reindex(coef.abs().sort_values(ascending=False).index).head(8).round(2))

joblib.dump(model, "model.joblib")
print("saved model.joblib")
