# 02. Pandas for Machine Learning

> **Prerequisites**: Basic Python + [01_NumPy.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/01_NumPy.md)  
> **Why This Matters in ML**: Real-world datasets come as CSVs or Excel tables with column names (`Area_sqft`, `Price`, `Gender`) and missing entries (`NaN`). NumPy alone cannot label columns or mix text and numbers cleanly. **Pandas** is the tool we use to load, clean, inspect, and engineer features before feeding data into any ML model.

---

## 1. Problem & Motivation: Why Do We Need Pandas?

### The Limitation of Raw NumPy Arrays
1. **No Column or Row Labels**: In NumPy, you access data via numbers (`data[:, 2]`), so you easily forget whether column `2` means `Age`, `Salary`, or `Price`.
2. **Same Data Type Only**: A NumPy array forces all columns into one type (`float` or `string`), whereas real tables have text (`"Laptop"`), integers (`150`), and decimals (`99.5`) together.
3. **Missing Data & Grouping**: Handling missing values (`NaN`), filtering by conditions, or grouping by categories (`groupby`) is clunky in plain NumPy.

### How Pandas Solves This
**Pandas** sits directly on top of NumPy and gives us **labeled, table-like data structures** with built-in SQL/Excel-style operations.

> **Hinglish Intuition**:  
> NumPy ek **calculator ka raw grid** hai (sirf numbers, koi heading nahi).  
> Pandas ek **programmable Excel sheet** hai Python ke andar — jisme har column ka naam hota hai, missing cells ko fill kar sakte ho, aur 1 line me filtering, sorting, aur correlation nikal sakte ho!

---

## 2. Core Data Structures: `Series` vs `DataFrame`

| Structure | Dimensions | What Is It? | ML Role |
|---|---|---|---|
| **`pd.Series`** | **1D** (Index + Values) | A single labeled column | Target vector `y` (e.g., `df["Price"]`) |
| **`pd.DataFrame`** | **2D** (Rows + Labeled Columns) | Full table (multiple `Series` sharing row index) | Feature matrix `X` (e.g., `df[["Area_sqft", "Rooms"]]`) |

```python
import pandas as pd

# Creating a DataFrame from a Python dictionary (each key = column name)
product_data = {
    "Products": ["Laptop", "Smartphone", "Tablet", "Headphones"],
    "Price":    [60000, 35000, 25000, 8000],
    "Sales":    [150, 400, 220, 500],
    "Profit":   [180000, 280000, 110000, 80000]
}

df = pd.DataFrame(product_data)
print(df)
print("Shape:", df.shape)      # (4, 4) -> 4 rows, 4 columns
print("Columns:", list(df.columns))
```

---

## 3. Data Loading & Initial Auditing (First 60 Seconds on Any Dataset)

Whenever you get a new dataset (`Simple_House_Price.csv` or `Student_Performance_Prediction.csv`), always run this **5-step audit** before training a model:

```python
df = pd.read_csv("Simple_House_Price.csv")

df.head()            # 1. First 5 rows (sanity check values)
df.shape             # 2. (rows, columns) -> N samples, p+1 columns
df.info()            # 3. Column names, non-null counts, and data types (int64, float64, object)
df.describe()        # 4. Summary stats (count, mean, std, min, 25%, 50%, 75%, max)
df.isnull().sum()    # 5. Count of missing values (NaN) per column
```

> **Exam & Lab Tip**:  
> Scikit-Learn's `LinearRegression` **crashes** if your dataset has `NaN` values or `object` (text/string) columns. Running `df.isnull().sum()` and `df.dtypes` are the **two essential pre-fitting checks** teachers look for in exams!

---

## 4. Selection & Indexing: `loc` vs `iloc` (Hard Topic Simplified)

Beginners constantly mix up `loc` and `iloc`. Here is the permanent distinction:

| Feature | `df.loc[row_label, col_label]` | `df.iloc[row_pos, col_pos]` |
|---|---|---|
| **Stands For** | **Loc**ation by **Label** (name) | **I**nteger **Loc**ation (0-based index position) |
| **Takes** | Column/Row names (`"Price"`, `"Laptop"`) | Integer positions (`0`, `1`, `2`) |
| **Slicing End (`a:b`)** | **Inclusive** (`loc[0:2]` gives rows 0, 1, 2!) | **Exclusive** (`iloc[0:2]` gives rows 0, 1 only!) |

> **Hinglish Memory Trick**:  
> - **`i` in `iloc` = Integer** (jaise Python list/NumPy indexing `0, 1, 2`, aur last number excluded hota hai).  
> - **`loc` = Label** (jaise roll number ya column ka naam `"Area_sqft"`, aur label slice me end included rehta hai).

```python
# Examples on df
df.loc[0, "Price"]            # Row index label 0, column "Price" -> 60000
df.loc[0:2, ["Products", "Profit"]]  # Rows 0, 1, 2 (inclusive) & 2 columns

df.iloc[0, 1]                 # Row 0, Column 1 -> 60000
df.iloc[0:2, 0:2]             # Rows 0, 1 (2 excluded), Columns 0, 1 (2 excluded)
```

---

## 5. Filtering, Sorting & The `df["col"]` vs `df[["col"]]` Trap

### Boolean Filtering & Sorting
```python
# Filter: products where Profit > 120,000
high_profit = df[df["Profit"] > 120000]

# Multiple conditions: use & (AND) or | (OR) with parentheses ()
top_deals = df[(df["Profit"] > 100000) & (df["Sales"] >= 200)]

# Sort by Profit highest first
sorted_df = df.sort_values(by="Profit", ascending=False)
```

### The Famous Scikit-Learn Shape Trap: `[]` vs `[[]]`
```python
X_wrong = df["Price"]      # Single brackets -> 1D Series, shape (N,)  -> CRASHES model.fit()!
X_right = df[["Price"]]    # Double brackets -> 2D DataFrame, shape (N, 1) -> WORKS!
y_right = df["Profit"]     # Target y SHOULD be 1D Series, shape (N,) -> WORKS!
```

> **Hinglish Rule**:  
> Scikit-Learn bolta hai: *"Input `X` hamesha ek 2D table (matrix) hona chahiye — bhale hi usme sirf 1 column ho!"*  
> Isliye `X` ke liye **double brackets `df[["col"]]`** aur `y` ke liye **single bracket `df["target"]`** use karo.

---

## 6. Data Cleaning, Grouping & Feature Engineering

### 1. Handling Missing Values (`NaN`)
Real datasets almost always have missing entries. We have two choices:
```python
# Option A: Drop rows containing missing values (safe only if very few rows are missing)
df_dropped = df.dropna()

# Option B: Impute (fill) missing values (standard in ML!)
df["Price"] = df["Price"].fillna(df["Price"].median())  # Median is safer if outliers exist
```
- **Why Median over Mean for Imputation?** If the column has extreme outliers (e.g., one billionaire's salary), `mean()` gets distorted, whereas `median()` stays stable.

### 2. Feature Engineering & Dropping Columns
In Assignment 2, we created a new feature and removed redundant ones:
```python
# Create a composite feature
df["Profit_per_Sale"] = df["Profit"] / df["Sales"]

# Drop an unwanted or redundant column (axis=1 means column!)
df_clean = df.drop(columns=["Products"])
```

### 3. GroupBy & Pearson Correlation Matrix
```python
# GroupBy: aggregate metrics per category (e.g., average salary by department)
# df.groupby("Category")["Sales"].mean()

# Correlation Matrix: checks relationship strength (-1 to +1) among numeric columns
corr_matrix = df.select_dtypes(include="number").corr(method="pearson")
```

---

## 7. Quick Cheat Sheet

| Task | Pandas Code |
|---|---|
| Load CSV | `df = pd.read_csv("file.csv")` |
| Save CSV (without row index) | `df.to_csv("out.csv", index=False)` |
| Check missing values | `df.isnull().sum()` |
| Fill missing values with median | `df["col"].fillna(df["col"].median())` |
| Select 2D features for ML | `X = df[["col1", "col2"]]` |
| Select 1D target for ML | `y = df["target"]` |
| Filter rows | `df[df["col"] > 100]` |
| Sort rows | `df.sort_values(by="col", ascending=False)` |
| Drop columns | `df.drop(columns=["col1", "col2"])` |
| Correlation matrix | `df.corr(numeric_only=True)` |

---

## 8. Exam, Lab & Viva Rapid-Fire Q&A

**Q1. What is the difference between a Pandas `Series` and a `DataFrame`?**  
- A `Series` is a **1D** labeled array (like a single column), whereas a `DataFrame` is a **2D** labeled table made of rows and multiple columns.

**Q2. Why does `model.fit(df["area"], df["price"])` fail in Scikit-Learn, and how do you fix it?**  
- `df["area"]` returns a **1D Series** of shape `(N,)`, while Scikit-Learn expects `X` to be a **2D array/DataFrame** of shape `(N, 1)`.  
- **Fix**: Use `df[["area"]]` (double brackets) or `df["area"].values.reshape(-1, 1)`.

**Q3. What is the difference between `df.loc[0:3]` and `df.iloc[0:3]`?**  
- `loc` uses **labels** and includes the end index (`0, 1, 2, 3` $\rightarrow$ 4 rows).  
- `iloc` uses **integer positions** and excludes the end index (`0, 1, 2` $\rightarrow$ 3 rows).

**Q4. Why do we pass `index=False` in `df.to_csv("clean.csv", index=False)`?**  
- Otherwise Pandas writes the row numbers (`0, 1, 2...`) as an extra unwanted `"Unnamed: 0"` column inside the CSV file, which later breaks feature counts when reloaded.

**Q5. Which imputation method is preferred when a numeric column contains extreme outliers — Mean or Median?**  
- **Median**, because mean gets pulled heavily toward extreme values, while median stays robust in the center of the sorted data.
