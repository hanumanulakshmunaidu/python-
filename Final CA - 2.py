# ================================
# 1. IMPORT LIBRARIES
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ================================
# GLOBAL STYLE (PREMIUM LOOK)
# ================================
sns.set_style("whitegrid")

plt.rcParams['figure.figsize'] = (10,6)
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 12

colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]
sns.set_palette(colors)

# ================================
# 2. LOAD DATASET
# ================================
# Load dataset
df = pd.read_csv("C:/Users/NARAYANA/Downloads/AI job market/AI_Job_Market_Trends_2026.csv")

print("Columns:", df.columns)
print(df.head())

# ================================
# 3. DATA CLEANING
# ================================
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(exclude=np.number).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].mean())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

df = df.drop_duplicates()

# ================================
# 4. AUTO DETECT COLUMNS
# ================================
def find_col(keys):
    for col in df.columns:
        for k in keys:
            if k in col.lower():
                return col
    return None

salary_col = find_col(['salary'])
location_col = find_col(['location', 'country'])
experience_col = find_col(['experience'])
employment_col = find_col(['employment', 'type'])
remote_col = find_col(['remote'])
job_col = find_col(['job', 'title'])

# ================================
# 5. FEATURE ENGINEERING
# ================================
if salary_col:
    df['salary_range'] = pd.cut(df[salary_col],
                               bins=[0,50000,100000,200000],
                               labels=['Low','Medium','High'])

# ================================
# 6. EDA (7 OBJECTIVES)
# ================================

# 1. Heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(numeric_only=True),
            annot=True, fmt=".2f",
            cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Heatmap", weight='bold')
plt.tight_layout()
plt.show()

# REGPLOT
if salary_col:
    corr = df.corr(numeric_only=True)[salary_col].drop(salary_col)
    best_feature = corr.abs().idxmax()

    plt.figure(figsize=(8,6))
    sns.regplot(x=df[best_feature], y=df[salary_col],
                scatter_kws={'alpha':0.4},
                line_kws={'color':'red'})
    plt.title(f"{best_feature} vs Salary", weight='bold')
    plt.tight_layout()
    plt.show()

# 2. Salary Distribution
if salary_col:
    sns.histplot(df[salary_col], kde=True, edgecolor='black')
    plt.title("Salary Distribution", weight='bold')
    plt.show()

# 3. Location
if location_col:
    top_loc = df[location_col].value_counts().head(10)
    sns.barplot(x=top_loc.values, y=top_loc.index)
    plt.title("Top Locations", weight='bold')
    plt.show()

# 4. Experience vs Salary
if experience_col and salary_col:
    sns.boxplot(x=df[experience_col], y=df[salary_col])
    plt.title("Experience vs Salary", weight='bold')
    plt.show()

# 5. Employment Type (Donut)
if employment_col:
    data = df[employment_col].value_counts()
    plt.pie(data, labels=data.index, autopct='%1.1f%%',
            wedgeprops={'width':0.4})
    plt.title("Employment Type", weight='bold')
    plt.show()

# 6. Remote vs Salary
if remote_col and salary_col:
    sns.boxplot(x=df[remote_col], y=df[salary_col])
    plt.title("Remote vs Salary", weight='bold')
    plt.show()

# 7. Job Roles
if job_col:
    top_jobs = df[job_col].value_counts().head(10)
    sns.barplot(x=top_jobs.values, y=top_jobs.index)
    plt.title("Top Job Roles", weight='bold')
    plt.show()

# ================================
# 7. MODEL BUILDING (ADVANCED)
# ================================
if salary_col:

    df_model = pd.get_dummies(df, drop_first=True)

    X = df_model.drop(columns=[salary_col])
    y = df_model[salary_col]

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # SCALING
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # RIDGE MODEL
    from sklearn.linear_model import Ridge
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    # CROSS VALIDATION
    from sklearn.model_selection import cross_val_score
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')

    print("CV Scores:", cv_scores)
    print("Average CV Score:", np.mean(cv_scores))

    # EVALUATION
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    print("\nModel Performance:")
    print("R2:", r2_score(y_test, y_pred))
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

    # ACTUAL VS PREDICTED
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], 'r--')
    plt.title("Actual vs Predicted", weight='bold')
    plt.show()

    # RESIDUAL PLOT
    sns.scatterplot(x=y_pred, y=(y_test - y_pred))
    plt.axhline(0, color='red', linestyle='--')
    plt.title("Residual Plot", weight='bold')
    plt.show()

else:
    print("Salary column not found")