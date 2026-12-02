# 12. Distance-Based ML Algorithms (K-Nearest Neighbors)

> **Prerequisites**: [01_NumPy.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/01_NumPy.md) & [10_Classification_Problems_and_Logistic_Regression.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/10_Classification_Problems_and_Logistic_Regression.md)  
> **Why This Matters in ML**: Linear and Logistic Regression assume a straight-line equation or hyperplane. **Distance-Based Algorithms** like **K-Nearest Neighbors (KNN)** throw away equations completely — they classify new data points simply by looking at who their closest neighbors are! Unlike linear models, KNN naturally captures complex, curvy decision boundaries.

---

## 1. Problem & Motivation: Learning Without Equations

Suppose data points form islands, circles, or spiral shapes where no straight line can separate Class A from Class B. Instead of forcing a global equation over the whole dataset, ask a much simpler question:
> *"When a brand-new student walks in, look at the **K most similar students** we've seen before — what happened to them?"*

### Core Properties of KNN
1. **Non-Parametric**: Makes **zero assumptions** about data shape (no $\beta_0, \beta_1$ weights!).
2. **Lazy Learner (Instance-Based Learning)**: During `.fit()`, KNN does almost **zero math** — it simply *memorizes* the training dataset! All the real distance computation happens during `.predict()`.

> **Hinglish Intuition**:  
> *"Dost batao kaun hain tumhare, mai bataunga tum kaun ho!"*  
> Maan lo ek naya banda colony me aaya. Tum uske sabse kareeb ke **5 padosiyon ($K=5$)** ko dekhte ho: agar 4 padosi Software Engineers hain aur 1 Doctor hai, toh majority vote se guess karte ho ki naya banda bhi **Software Engineer** hoga!  
> Aur KNN **Lazy Learner** isliye kahlata hai kyunki training time pe kuch nahi padhta — jab exam me naya test point aata hai tab saare training points se distance nikalta hai!

---

## 2. How KNN Works (Step-by-Step)

Given a hyperparameter **$K$** (number of neighbors) and a new unseen query point $\mathbf{x}_{\text{new}}$:

1. **Compute Distance**: Calculate the distance between $\mathbf{x}_{\text{new}}$ and **every single point** in the training dataset.
2. **Sort & Select Top $K$**: Pick the **$K$ closest training points** (smallest distances).
3. **Predict**:
   - **KNN Classification**: Take **Majority Vote** among the $K$ neighbors' labels.
   - **KNN Regression**: Take the **Average (Mean)** of the $K$ neighbors' target values!

---

## 3. Distance Metrics Math + Solved Numerical

How do we measure "closeness" in $p$-dimensional space between point $\mathbf{x} = (x_1, x_2, \dots, x_p)$ and point $\mathbf{y} = (y_1, y_2, \dots, y_p)$?

### 1. Euclidean Distance ($L_2$ Norm — Default in Scikit-Learn)
Straight-line ("as the crow flies") geometric distance:
$$d_{\text{Euclidean}}(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_{j=1}^{p} (x_j - y_j)^2}$$

### 2. Manhattan Distance ($L_1$ Norm / "Taxicab" Distance)
Distance traveling only along axis grid lines (like walking city blocks):
$$d_{\text{Manhattan}}(\mathbf{x}, \mathbf{y}) = \sum_{j=1}^{p} |x_j - y_j|$$
*(Prefer Manhattan over Euclidean in **high-dimensional datasets** or when features contain outliers!)*

### 3. Minkowski Distance (General Formula)
Unifies both! Controlled by power parameter `p`:
$$d_{\text{Minkowski}}(\mathbf{x}, \mathbf{y}) = \left(\sum_{j=1}^{p} |x_j - y_j|^p \right)^{1/p}$$
- Set `p = 1` $\implies$ **Manhattan Distance**
- Set `p = 2` $\implies$ **Euclidean Distance**

### Solved Exam Numerical
Compute Euclidean and Manhattan distance between Point $A = (1, 2)$ and Point $B = (4, 6)$:

1. **Euclidean Distance ($L_2$)**:
   $$d = \sqrt{(4 - 1)^2 + (6 - 2)^2} = \sqrt{3^2 + 4^2} = \sqrt{9 + 16} = \sqrt{25} = \mathbf{5.0}$$
2. **Manhattan Distance ($L_1$)**:
   $$d = |4 - 1| + |6 - 2| = 3 + 4 = \mathbf{7.0}$$

---

## 4. Choosing Hyperparameter $K$ (Bias–Variance in KNN!)

Selecting $K$ directly controls Underfitting vs Overfitting:

| Value of $K$ | Behavior & Decision Boundary | Bias / Variance | Diagnosis |
|---|---|---|---|
| **$K = 1$ (Too Small)** | Looks at only 1 closest neighbor; jagged islands around single noisy points | **Low Bias, High Variance** | **Overfitting!** |
| **Moderate $K$ (e.g., `5, 7`)** | Smooth, stable boundary ignoring isolated noise | **Balanced** | **Optimal Fit!** |
| **$K = N$ (Too Large)** | Includes almost the entire dataset; predicts global majority class everywhere | **High Bias, Low Variance** | **Underfitting!** |

> **Exam Tip (Why Odd $K$?)**:  
> In **binary classification**, always prefer an **odd integer** for $K$ (`3, 5, 7`) so majority voting **never ends in a tie** (e.g., 2 vs 2 tie with $K=4$!).

---

## 5. Two Critical Traps in Distance-Based ML (Hard Topics Simplified)

### Trap 1: Feature Scale Distortion (Mandatory Feature Scaling!)
Because KNN sums squared differences across features, **whichever feature has larger numbers dominates the entire distance**!

Look at two customers:
- Customer 1: `Age = 22`, `Salary = 50,000`
- Customer 2: `Age = 45`, `Salary = 60,000`

Calculate Euclidean components:
- $(\Delta \text{Age})^2 = (45 - 22)^2 = \mathbf{529}$
- $(\Delta \text{Salary})^2 = (60000 - 50000)^2 = \mathbf{100{,}000{,}000}$!

Even though Age doubled (`22` to `45`), `Salary` completely crushes `Age` by nearly $200{,}000\times$! KNN effectively ignores `Age` completely unless you apply **Feature Scaling** (`StandardScaler` or `MinMaxScaler`) first!

### Trap 2: The Curse of Dimensionality
As number of features $p$ becomes very large (e.g., $p = 500$ columns), all points in high-dimensional space become almost equally far apart from each other — so "nearest neighbor" loses its meaning, and prediction speed slows way down!

---

## 6. Verified Python Demo: How Unscaled Features Break KNN!

Watch what happens when target depends on `Age`, while `Salary` has huge unscaled numbers (`20,000`–`120,000`):

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

np.random.seed(42)
age    = np.random.randint(20, 60, 200)
salary = np.random.randint(20000, 120000, 200)
y = (age > 40).astype(int)                 # True rule depends ONLY on Age!
X = np.column_stack([age, salary])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 1. Raw unscaled KNN -> crushed by Salary's huge numbers!
knn_raw = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)

# 2. Scaled KNN Pipeline -> puts Age and Salary on equal footing!
knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(X_train, y_train)

print("Unscaled KNN Test Accuracy:", round(knn_raw.score(X_test, y_test), 4))
print("Scaled KNN Test Accuracy  :", round(knn_scaled.score(X_test, y_test), 4))

# Verified Output:
# Unscaled KNN Test Accuracy: 0.55    (Basically random coin flip!)
# Scaled KNN Test Accuracy  : 0.975   (Massive jump just from Feature Scaling!)
```

---

## 7. Pros, Cons & When to Use KNN

| Pros | Cons |
|---|---|
| Zero assumptions; adapts to non-linear boundaries naturally | **Slow at prediction time** ($O(N \cdot p)$ per query — must check all training points!) |
| Instant "training" (Lazy learner); easy to understand and debug | **Breaks completely without Feature Scaling** |
| Works seamlessly for multi-class problems and regression | Struggles with large datasets ($N \gg 100k$), high dimensions ($p \gg 50$), and missing values |

---

## 8. Exam, Lab & Viva Rapid-Fire Q&A

**Q1. Why is KNN called a "Lazy Learner" and a "Non-Parametric" algorithm?**  
- **Lazy Learner**: It builds no mathematical formula during training; it just stores the dataset and waits until prediction time to compute distances.  
- **Non-Parametric**: It does not assume a fixed equation form (like a line) or fixed parameter count regardless of data size.

**Q2. What happens in KNN when $K = 1$ vs when $K$ is very large?**  
- $K = 1$ causes **Overfitting (High Variance)** because every single noisy training point creates its own tiny decision pocket.  
- Very large $K$ causes **Underfitting (High Bias)** because the boundary over-smooths and tends to predict the majority class everywhere.

**Q3. Why should we choose an odd number for $K$ in binary classification?**  
- To avoid **tie votes** between the two classes when predicting by majority vote.

**Q4. Why is Feature Scaling mandatory before running KNN?**  
- Because KNN relies on distance formulas; features with large numerical ranges (`Salary` in thousands) completely dominate features with small ranges (`Age` 20–60), ruining neighbor selection.

**Q5. How do you switch between Euclidean and Manhattan distance in Scikit-Learn's `KNeighborsClassifier`?**  
- Set parameter `p=2` (default) for **Euclidean distance**, or `p=1` for **Manhattan distance** (or pass `metric="manhattan"`).
