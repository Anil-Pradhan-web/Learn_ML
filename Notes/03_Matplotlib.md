# 03. Matplotlib for Machine Learning

> **Prerequisites**: [01_NumPy.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/01_NumPy.md) and [02_Pandas.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/02_Pandas.md)  
> **Why This Matters in ML**: Before you ever build a model, you **look at your data** to spot outliers, linear/non-linear trends, and skewed distributions. After building a model, you **look at your errors** (regression lines, residual plots, training vs test MSE curves) to diagnose underfitting and overfitting.

---

## 1. Problem & Motivation: Why Visualize Data in ML?

Numbers alone can lie! Two completely different datasets can have the exact same `mean`, `standard deviation`, and `correlation` — one might be a clean straight line while the other is a curved parabola or ruined by a single outlier.

In Machine Learning, **Matplotlib** solves two major needs:
1. **Exploratory Data Analysis (EDA)**: Seeing how features relate to the target (`Hours_Studied` vs `Exam_Score`) and spotting outliers or clusters.
2. **Model Diagnostics**: Visualizing regression fit lines, residual errors ($y - \hat{y}$), and overfitting curves (Train MSE vs Test MSE).

> **Hinglish Intuition**:  
> Sirf `mean` ya `R^2` dekhna aisa hai jaise bina X-ray dekhe sirf patient ka temperature check karna.  
> **Matplotlib ML ka X-Ray machine hai** — ye seedha dikhata hai ki data straight line hai ya curved, koi crazy outlier hai kya, aur model overfit kar raha hai ya underfit!

---

## 2. Anatomy of a Matplotlib Plot & Two Coding Styles

Understanding **Figure** vs **Axes** prevents 90% of plotting confusion:
- **`Figure`**: The entire outer canvas / window (like the blank page).
- **`Axes`**: The actual plot box inside the figure (with X-axis, Y-axis, title, ticks, and plotted lines/points). One `Figure` can contain multiple `Axes` (subplots).

### Style 1: Pyplot State-Based API (`plt.plot(...)`) — Fast & Simple
Best when drawing **one quick chart**:
```python
import matplotlib.pyplot as plt

plt.figure(figsize=(7, 4))
plt.plot([1, 2, 3], [10, 20, 30], marker="o", label="Trend")
plt.title("Simple Line Plot")
plt.xlabel("X Axis")
plt.ylabel("Y Axis")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()
```

### Style 2: Object-Oriented API (`fig, ax = plt.subplots()`) — Clean & Scalable
Best when placing **multiple plots side-by-side** (e.g., Regression Line + Residual Plot):
```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))  # 1 row, 2 columns

ax1.scatter(X_test, y_test, color="blue")
ax1.set_title("Actual vs Predicted")
ax1.set_xlabel("Area")

ax2.hist(residuals, bins=15, color="orange", edgecolor="black")
ax2.set_title("Residual Distribution")

plt.tight_layout()   # Prevents overlapping titles/labels!
plt.show()
```

> **Hinglish Difference (`plt` vs `ax`)**:  
> - `plt.title(...)` tab use karo jab ek single chart ho (jaise notebook me ek question ka akela graph).  
> - `ax1.set_title(...)` tab use karo jab ek saath 2–3 charts side-by-side dikhane hon (`plt.subplots(1, 2)`). Notice karo ki `ax` ke saath `set_title`, `set_xlabel`, `set_ylabel` lagta hai!

---

## 3. The 6 Essential Plots in ML (When to Use What?)

Choosing the wrong chart is a common lab mistake. Use this decision guide:

| Plot Type | Function | Best Used When... | ML Example |
|---|---|---|---|
| **Scatter Plot** | `plt.scatter(x, y)` | Comparing **2 continuous variables** | `Area_sqft` vs `Price` (detecting linearity/outliers) |
| **Line Plot** | `plt.plot(x, y)` | Tracking trends over an **ordered sequence** | Train MSE vs Test MSE across degrees `2, 3, 4` |
| **Histogram** | `plt.hist(x, bins=...)` | Viewing the **distribution / shape** of 1 variable | Checking if `Price` or residuals are Normal (bell-shaped) |
| **Bar Chart** | `plt.bar(cat, val)` | Comparing **categories** | Profit per Product (`Laptop`, `Phone`, `Tablet`) |
| **Pie Chart** | `plt.pie(vals, labels=...)` | Showing **percentage share** of a whole (few categories) | Sales contribution % by product |
| **Heatmap** | `plt.matshow(matrix)` | Visualizing a **2D matrix** with colors | Pearson Correlation Matrix across all features |

### Code Snippets for Key ML Plots

#### 1. Scatter Plot with Annotations & Bubble Size
```python
plt.figure(figsize=(7, 4.5))
plt.scatter(df["Price"], df["Sales"], s=df["Profit"]/500, c=df["Profit"],
            cmap="viridis", alpha=0.75, edgecolors="black")
plt.colorbar(label="Profit (INR)")
plt.title("Price vs Sales (Size & Color = Profit)")
plt.xlabel("Price")
plt.ylabel("Sales")
plt.grid(True, linestyle="--", alpha=0.5)
plt.show()
```

#### 2. Histogram (Frequency Distribution)
```python
plt.figure(figsize=(7, 4))
plt.hist(df["Sales"], bins=5, color="royalblue", edgecolor="black", alpha=0.8)
plt.title("Sales Distribution")
plt.xlabel("Sales Range")
plt.ylabel("Frequency (Count)")
plt.show()
```
- **What does `bins` control?** It divides the continuous number range into `N` equal buckets. Too few bins hide details; too many bins look noisy.

#### 3. Annotated Correlation Heatmap (Pure Matplotlib)
```python
corr = df.corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(6, 5))
cax = ax.matshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
fig.colorbar(cax)
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=30, ha="left")
ax.set_yticklabels(corr.columns)
plt.title("Pearson Correlation Heatmap", y=1.15)
plt.show()
```

---

## 4. Must-Know ML Diagnostic Plots (Exam & Lab Goldmine)

### 1. Regression Fit Line Plot
Always plot actual data points as a **scatter** and the model's prediction as a **smooth line**:
```python
plt.scatter(X_test, y_test, color="blue", alpha=0.6, label="Actual Data")
x_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
plt.plot(x_line, model.predict(x_line), color="red", linewidth=2.5, label="Regression Line")
plt.legend()
plt.show()
```

### 2. Residual Plot ($e_i = y_i - \hat{y}_i$)
A residual plot checks whether Linear Regression is actually valid:
```python
residuals = y_test - y_pred
plt.scatter(y_pred, residuals, color="darkorange", edgecolors="black", alpha=0.7)
plt.axhline(y=0, color="black", linestyle="--", linewidth=1.5)  # Zero-error reference line
plt.title("Residual Plot")
plt.xlabel("Predicted Value")
plt.ylabel("Residual Error (Actual - Predicted)")
plt.show()
```
- **How to read it (Hinglish)**:
  - Agar points **`y = 0` line ke upar-neeche randomly bikhre hue hain** (random cloud), toh **Linear model bilkul fit hai**!
  - Agar residuals ek **U-shape curve** bana rahe hain, matlab data me **non-linear pattern** hai $\rightarrow$ **Polynomial Regression** use karne ki zaroorat hai!

---

## 5. Common Mistakes & Best Practices

1. **Always Call `plt.tight_layout()`**: Fixes cut-off titles and overlapping labels in multi-panel figures.
2. **Never Forget `plt.legend()`**: Calling `label="..."` inside `plot()` or `scatter()` does nothing unless `plt.legend()` is called.
3. **Order of `savefig()` vs `show()`**: If saving a plot to disk (`plt.savefig("plot.png", dpi=150, bbox_inches="tight")`), ALWAYS call `savefig()` **before** `plt.show()`, because `plt.show()` clears the figure!
4. **Bar Chart vs Histogram**:
   - **Bar chart**: Gaps between bars; used for **categorical data** (`Laptop`, `Tablet`).
   - **Histogram**: Bars touch each other; used for **continuous numerical frequency distributions** (`Ages`, `Prices`).

---

## 6. Exam, Lab & Viva Rapid-Fire Q&A

**Q1. What is the difference between a Bar Chart and a Histogram?**  
- A **Bar Chart** compares discrete **categories** (has gaps between bars), while a **Histogram** shows the frequency distribution of a **continuous numerical variable** split into intervals (`bins`) with touching bars.

**Q2. Which plot is best for checking correlation or linearity between two continuous variables?**  
- A **Scatter Plot** (`plt.scatter(x, y)`), because each point shows an $(x_i, y_i)$ pair, immediately revealing positive/negative trends, clusters, or extreme outliers.

**Q3. Why did `plt.savefig("out.png")` produce a completely blank white image?**  
- Because `plt.show()` was called *before* `plt.savefig()`, which cleared the active canvas. Always save before showing.

**Q4. In a Residual Plot, what pattern indicates a good linear fit vs a non-linear problem?**  
- Random scatter evenly spread around the horizontal `y = 0` line indicates a **good linear fit**. A clear U-shape or curved pattern means the linear model is missing non-linear structure (**underfitting**).

**Q5. What is the purpose of `plt.figure(figsize=(w, h))` and `plt.tight_layout()`?**  
- `figsize` controls the width and height (in inches) of the figure canvas, and `tight_layout()` automatically adjusts spacing between subplots so axis labels and titles don't overlap.
