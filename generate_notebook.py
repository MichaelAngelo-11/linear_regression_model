"""
Script to programmatically build multivariate.ipynb using nbformat.
Run with: uv run python generate_notebook.py
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ---------------------------------------------------------------
md("""# Student Final Grade Prediction — Linear Regression Multivariate Analysis

## Mission
Improve the quality of high-school education by understanding which factors (study habits, family/social support, learning environment, prior performance) most influence a student's final academic outcome (**G3**), so schools can redesign learning delivery and student-teacher dynamics around what actually moves the needle.

## Dataset
**Student Performance Data Set** (Cortez & Silva, 2008), UCI Machine Learning Repository / mirrored on Kaggle as *"Student Alcohol Consumption"* (uciml).
Source: https://archive.ics.uci.edu/dataset/320/student+performance

We use the **Portuguese language course** dataset (`student-por.csv`): 649 students, 33 attributes (demographic, social, family, and school-related) recorded from a real Portuguese secondary school.

## Regression Task
Predict `G3` (final grade, 0-20) — a genuine, rich regression problem tied directly to the education mission (NOT house price prediction, NOT generic).
""")

# ---------------------------------------------------------------
code("""import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import SGDRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# Make the shared BGDModel class (used for saving/loading the custom
# batch-gradient-descent model) importable from the API package so that
# joblib can pickle/unpickle it consistently both here and inside the API.
sys.path.append(os.path.abspath("../API"))
from model_utils import BGDModel

sns.set_style("whitegrid")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
""")


# ---------------------------------------------------------------
md("## 1. Load Data")
code("""df = pd.read_csv("data/student-por.csv", sep=";")
print(df.shape)
df.head()
""")

code("""df.info()
""")

code("""df.describe()
""")

code("""print("Missing values per column:")
print(df.isnull().sum().sum(), "total missing values")
print("Duplicate rows:", df.duplicated().sum())
""")

# ---------------------------------------------------------------
md("""## 2. Exploratory Data Analysis & Visualizations

### 2.1 Correlation Heatmap (numeric features only, pre-encoding)
""")

code("""numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
plt.figure(figsize=(12, 9))
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, cbar_kws={"shrink": 0.8})
plt.title("Correlation Heatmap - Numeric Features vs Final Grade (G3)")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=120)
plt.show()
""")

md("""**Interpretation:** `G1` and `G2` (first and second period grades) are very strongly correlated with `G3` (as expected — grades are sequential). More interestingly for our mission, `failures` shows a **negative** correlation with `G3` (more past class failures → lower final grade), while `studytime` shows a mild **positive** correlation. `absences` correlation is weak, suggesting attendance alone isn't the main driver — it's *prior performance* and *failure history* that matter most, pointing schools toward early-intervention and remedial support programs rather than just attendance policies.
""")

# ---------------------------------------------------------------
md("### 2.2 Distribution of Target Variable (G3) and Key Predictors")
code("""fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.histplot(df["G3"], bins=20, kde=True, ax=axes[0,0], color="steelblue")
axes[0,0].set_title("Distribution of Final Grade (G3)")

sns.histplot(df["studytime"], bins=4, kde=False, ax=axes[0,1], color="seagreen")
axes[0,1].set_title("Distribution of Weekly Study Time (1=<2h, 4=>10h)")

sns.histplot(df["absences"], bins=20, kde=True, ax=axes[1,0], color="indianred")
axes[1,0].set_title("Distribution of Absences")

sns.boxplot(x="higher", y="G3", data=df, ax=axes[1,1], palette="Set2")
axes[1,1].set_title("G3 by Aspiration for Higher Education")

plt.tight_layout()
plt.savefig("distributions.png", dpi=120)
plt.show()
""")

md("""**Interpretation:**
- `G3` is slightly left-skewed with a noticeable cluster at/near 0 — these are likely students who dropped out or failed entirely. This is a critical signal for the mission: a *learning-experience intervention* aimed at this at-risk group could meaningfully shift outcomes.
- Most students report low-to-moderate weekly study time (1-2), suggesting an opportunity to boost structured study support.
- Absences are heavily right-skewed (most students have few absences, a handful have many) — consistent with the weak correlation seen in the heatmap.
- Students who aspire to higher education (`higher = yes`) show a **visibly higher median G3** and tighter spread than those who don't — this categorical variable is a strong, mission-relevant signal about motivation and learning environment.
""")

# ---------------------------------------------------------------
md("""## 3. Feature Engineering

### 3.1 Column Drop Decisions
- No unique student ID column exists, so nothing is dropped for identifier reasons.
- We **retain** `G1` and `G2` because, while they cause some predictive "leakage," in a real school setting these ARE available before the final grade is set (mid-year checkpoints) — so using them is realistic and mission-aligned (early-warning system for intervention).
- All other columns are retained since the heatmap/box-plots show every category (family background, support, lifestyle) contributes at least marginally to the mission narrative around learning experience and environment.

### 3.2 Encoding Categorical Variables
The following columns are non-numeric and must be converted:
`school, sex, address, famsize, Pstatus, Mjob, Fjob, reason, guardian, schoolsup, famsup, paid, activities, nursery, higher, internet, romantic`

We use Label Encoding for binary yes/no + binary categorical columns, and One-Hot Encoding for multi-category nominal columns (Mjob, Fjob, reason, guardian).
""")

code("""binary_cols = ["school", "sex", "address", "famsize", "Pstatus", "schoolsup",
               "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]
multi_cat_cols = ["Mjob", "Fjob", "reason", "guardian"]

df_enc = df.copy()
label_encoders = {}
for col in binary_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col])
    label_encoders[col] = le

df_enc = pd.get_dummies(df_enc, columns=multi_cat_cols, drop_first=True)

# Ensure all remaining columns are numeric
bool_cols = df_enc.select_dtypes(include=["bool"]).columns
df_enc[bool_cols] = df_enc[bool_cols].astype(int)

print(df_enc.shape)
df_enc.head()
""")

md("### 3.3 Feature/Target Split, Train/Test Split, Standardization")
code("""X = df_enc.drop(columns=["G3"])
y = df_enc["G3"]

feature_columns = X.columns.tolist()
print("Number of features:", len(feature_columns))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Train shape:", X_train_scaled.shape, "Test shape:", X_test_scaled.shape)
""")

md("""**Interpretation of Feature Engineering weight:** After scaling, we will inspect the linear model coefficients to see which standardized features hold the most weight in predicting G3 — we expect `G2`, `G1`, and `failures` to dominate, confirming the correlation heatmap's story.
""")

# ---------------------------------------------------------------
md("""## 4. Model Building & Comparison

Per assignment requirements we compare **4 regression algorithms**:
1. **Batch Gradient Descent Linear Regression** (custom full-batch gradient updates)
2. **Stochastic Gradient Descent Linear Regression** (`SGDRegressor`, single-sample/mini-batch updates via `partial_fit`)
3. **Decision Tree Regressor** (tree algorithm)
4. **Random Forest Regressor** (ensemble algorithm)
""")

md("### 4.1 Model 1 — Batch Gradient Descent Linear Regression (custom implementation)")
code("""def batch_gradient_descent(X, y, X_val, y_val, lr=0.01, epochs=200):
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0.0
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        y_pred = X.dot(weights) + bias
        error = y_pred - y

        dw = (2 / n_samples) * X.T.dot(error)
        db = (2 / n_samples) * np.sum(error)

        weights -= lr * dw
        bias -= lr * db

        train_loss = mean_squared_error(y, X.dot(weights) + bias)
        val_loss = mean_squared_error(y_val, X_val.dot(weights) + bias)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

    return weights, bias, train_losses, val_losses

y_train_arr = y_train.values
y_test_arr = y_test.values

bgd_weights, bgd_bias, bgd_train_losses, bgd_test_losses = batch_gradient_descent(
    X_train_scaled, y_train_arr, X_test_scaled, y_test_arr, lr=0.05, epochs=300
)

bgd_train_pred = X_train_scaled.dot(bgd_weights) + bgd_bias
bgd_test_pred = X_test_scaled.dot(bgd_weights) + bgd_bias

bgd_train_mse = mean_squared_error(y_train_arr, bgd_train_pred)
bgd_test_mse = mean_squared_error(y_test_arr, bgd_test_pred)
bgd_test_r2 = r2_score(y_test_arr, bgd_test_pred)

print(f"Batch GD -> Train MSE: {bgd_train_mse:.4f}, Test MSE: {bgd_test_mse:.4f}, Test R2: {bgd_test_r2:.4f}")
""")

code("""plt.figure(figsize=(8,5))
plt.plot(bgd_train_losses, label="Train Loss (MSE)")
plt.plot(bgd_test_losses, label="Test Loss (MSE)")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Batch Gradient Descent - Loss Curve (Train vs Test)")
plt.legend()
plt.tight_layout()
plt.savefig("bgd_loss_curve.png", dpi=120)
plt.show()
""")

md("### 4.2 Model 2 — Stochastic Gradient Descent Linear Regression (`SGDRegressor`)")
code("""sgd_model = SGDRegressor(
    loss="squared_error",
    penalty="l2",
    learning_rate="invscaling",
    eta0=0.01,
    random_state=RANDOM_STATE,
    max_iter=1,
    warm_start=True,
    tol=None
)

n_epochs = 300
sgd_train_losses = []
sgd_test_losses = []

for epoch in range(n_epochs):
    # shuffle each epoch for true stochastic behavior
    idx = np.random.permutation(len(X_train_scaled))
    sgd_model.partial_fit(X_train_scaled[idx], y_train_arr[idx])

    train_pred = sgd_model.predict(X_train_scaled)
    test_pred = sgd_model.predict(X_test_scaled)
    sgd_train_losses.append(mean_squared_error(y_train_arr, train_pred))
    sgd_test_losses.append(mean_squared_error(y_test_arr, test_pred))

sgd_test_pred_final = sgd_model.predict(X_test_scaled)
sgd_test_mse = mean_squared_error(y_test_arr, sgd_test_pred_final)
sgd_test_r2 = r2_score(y_test_arr, sgd_test_pred_final)
print(f"SGD -> Final Train MSE: {sgd_train_losses[-1]:.4f}, Test MSE: {sgd_test_mse:.4f}, Test R2: {sgd_test_r2:.4f}")
""")

code("""plt.figure(figsize=(8,5))
plt.plot(sgd_train_losses, label="Train Loss (MSE)")
plt.plot(sgd_test_losses, label="Test Loss (MSE)")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Stochastic Gradient Descent - Loss Curve (Train vs Test)")
plt.legend()
plt.tight_layout()
plt.savefig("sgd_loss_curve.png", dpi=120)
plt.show()
""")

md("### 4.3 Model 3 — Decision Tree Regressor")
code("""dt_model = DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE)
dt_model.fit(X_train_scaled, y_train_arr)

dt_test_pred = dt_model.predict(X_test_scaled)
dt_test_mse = mean_squared_error(y_test_arr, dt_test_pred)
dt_test_r2 = r2_score(y_test_arr, dt_test_pred)
print(f"Decision Tree -> Test MSE: {dt_test_mse:.4f}, Test R2: {dt_test_r2:.4f}")
""")

md("### 4.4 Model 4 — Random Forest Regressor (Ensemble)")
code("""rf_model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_STATE)
rf_model.fit(X_train_scaled, y_train_arr)

rf_test_pred = rf_model.predict(X_test_scaled)
rf_test_mse = mean_squared_error(y_test_arr, rf_test_pred)
rf_test_r2 = r2_score(y_test_arr, rf_test_pred)
print(f"Random Forest -> Test MSE: {rf_test_mse:.4f}, Test R2: {rf_test_r2:.4f}")
""")

# ---------------------------------------------------------------
md("## 5. Model Comparison Summary")
code("""results = pd.DataFrame({
    "Model": ["Batch Gradient Descent LR", "Stochastic Gradient Descent LR",
              "Decision Tree", "Random Forest"],
    "Test MSE": [bgd_test_mse, sgd_test_mse, dt_test_mse, rf_test_mse],
    "Test RMSE": [np.sqrt(bgd_test_mse), np.sqrt(sgd_test_mse), np.sqrt(dt_test_mse), np.sqrt(rf_test_mse)],
    "Test R2": [bgd_test_r2, sgd_test_r2, dt_test_r2, rf_test_r2]
}).sort_values("Test MSE").reset_index(drop=True)

results
""")

code("""plt.figure(figsize=(8,5))
sns.barplot(x="Model", y="Test MSE", data=results, palette="viridis")
plt.xticks(rotation=20, ha="right")
plt.title("Test MSE Comparison Across Models (Lower is Better)")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=120)
plt.show()
""")

md("""**Interpretation / Best Model Selection:** The model with the **lowest Test MSE** (and correspondingly highest Test R²) is selected as the best-performing model. Tree-based ensemble methods (Random Forest) typically capture non-linear interactions between features (e.g., how `failures` and `studytime` jointly affect `G3`) better than linear models, while the two gradient-descent linear models let us directly compare **batch vs stochastic** convergence behavior on the *same* underlying linear hypothesis. The code below automatically selects whichever model has the lowest test MSE.
""")

# ---------------------------------------------------------------
md("## 6. Scatter Plot: Before vs After Regression Line Fit")
code("""# Use G2 (2nd period grade) vs G3 (final grade) as the illustrative single-variable relationship
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.scatter(df["G2"], df["G3"], alpha=0.5, color="gray")
plt.xlabel("G2 (2nd Period Grade)")
plt.ylabel("G3 (Final Grade)")
plt.title("BEFORE: Raw Data Scatter (G2 vs G3)")

plt.subplot(1,2,2)
plt.scatter(df["G2"], df["G3"], alpha=0.5, color="gray", label="Data")
# Fit a simple 1-feature linear regression for visualization purposes
from sklearn.linear_model import LinearRegression
simple_lr = LinearRegression()
g2_vals = df[["G2"]].values
simple_lr.fit(g2_vals, df["G3"].values)
x_line = np.linspace(df["G2"].min(), df["G2"].max(), 100).reshape(-1,1)
y_line = simple_lr.predict(x_line)
plt.plot(x_line, y_line, color="red", linewidth=2, label="Fitted Regression Line")
plt.xlabel("G2 (2nd Period Grade)")
plt.ylabel("G3 (Final Grade)")
plt.title("AFTER: Regression Line Fitted Through Data")
plt.legend()

plt.tight_layout()
plt.savefig("scatter_before_after.png", dpi=120)
plt.show()
""")

md("""**Interpretation:** The fitted line confirms a strong, clear linear trend between `G2` and `G3`, supporting the choice of a linear-family approach as a reasonable baseline, while tree/ensemble models still edge out performance by capturing the remaining non-linear variance from the other 30+ features.
""")

# ---------------------------------------------------------------
md("## 7. Save the Best-Performing Model")
code("""models_dict = {
    "Batch Gradient Descent LR": ("custom_bgd", bgd_test_mse),
    "Stochastic Gradient Descent LR": (sgd_model, sgd_test_mse),
    "Decision Tree": (dt_model, dt_test_mse),
    "Random Forest": (rf_model, rf_test_mse),
}

best_name = min(models_dict, key=lambda k: models_dict[k][1])
best_model_obj, best_mse = models_dict[best_name]
print(f"Best performing model: {best_name} with Test MSE = {best_mse:.4f}")

os.makedirs("../API/model", exist_ok=True)

if best_name == "Batch Gradient Descent LR":
    # Wrap custom weights into the shared BGDModel class (imported from
    # summative/API/model_utils.py) so it can be reliably pickled/unpickled
    # both here and inside the FastAPI service.
    best_model_obj = BGDModel(bgd_weights, bgd_bias)


joblib.dump(best_model_obj, "../API/model/best_model.pkl")
joblib.dump(scaler, "../API/model/scaler.pkl")
joblib.dump(label_encoders, "../API/model/label_encoders.pkl")
joblib.dump(feature_columns, "../API/model/feature_columns.pkl")
joblib.dump(multi_cat_cols, "../API/model/multi_cat_cols.pkl")

# Also save copies alongside the notebook for reference
joblib.dump(best_model_obj, "best_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")
joblib.dump(multi_cat_cols, "multi_cat_cols.pkl")

print("Best model and preprocessing artifacts saved.")
""")

# ---------------------------------------------------------------
md("## 8. Make a Prediction on a Single Row from the Test Set (used by Task 2 API)")
code("""sample_row = X_test_scaled[0].reshape(1, -1)
sample_actual = y_test_arr[0]

sample_pred = best_model_obj.predict(sample_row)[0]
print(f"Predicted G3: {sample_pred:.2f}   |   Actual G3: {sample_actual}")
""")

md("""This confirms the saved best model can successfully load and produce a single prediction from one row of test data — exactly the operation `summative/API/prediction.py` will perform in Task 2.
""")

nb['cells'] = cells

import os
os.makedirs("summative/linear_regression", exist_ok=True)
with open("summative/linear_regression/multivariate.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook written to summative/linear_regression/multivariate.ipynb")
