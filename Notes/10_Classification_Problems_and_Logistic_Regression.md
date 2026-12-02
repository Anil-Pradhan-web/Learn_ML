# 10. Classification Problems & Logistic Regression

> **Prerequisites**: [05_Prediction_Problems_Using_Regression.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/05_Prediction_Problems_Using_Regression.md) & [09_Model_Validation_Train_Test_Split.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/09_Model_Validation_Train_Test_Split.md)  
> **Why This Matters in ML**: Not every ML problem asks *"How much?"* — huge real-world tasks ask *"Yes or No?"* (`Spam` vs `Not Spam`, `Fraud` vs `Legit`, `Disease` vs `Healthy`). **Logistic Regression** is the foundational classification algorithm, and its **Sigmoid function** is the exact building block used inside modern Neural Networks!

---

## 1. Problem & Motivation: Regression vs Classification

| Feature | Regression | Classification |
|---|---|---|
| **Target Type ($y$)** | **Continuous number** ($\in \mathbb{R}$) | **Discrete category / class label** (`0` or `1`, `"Cat"` / `"Dog"`) |
| **Question** | *"What will the house price be?"* | *"Will the student Pass (1) or Fail (0)?"* |
| **Output** | Numeric quantity (`64.5 Lakhs`) | Class label + Probability (`0.88` $\rightarrow$ `Pass`) |
| **Types** | Simple / Multiple / Polynomial | **Binary** (2 classes) & **Multi-class** (3+ classes) |

### Why Does Linear Regression FAIL for Classification?
Suppose `Fail = 0` and `Pass = 1`, and you fit a straight line $\hat{y} = \beta_0 + \beta_1 x$:
1. **Invalid Bounds**: A straight line shoots below `0` and above `1` (what does a probability of `-0.4` or `+1.8` even mean?!).
2. **Ruined by Outliers**: Adding one topper who studied 25 hours tilts the straight line horizontally, shifting the `0.5` cutoff and misclassifying borderline students!

**Solution**: Squash the straight-line output inside $(0, 1)$ using the **Sigmoid Function** $\rightarrow$ **Logistic Regression**!

---

## 2. Logistic Regression & The Sigmoid Function (Hard Topic Simplified)

*(Note the confusing historical name: despite having "Regression" in its name, **Logistic Regression is a CLASSIFICATION algorithm**, not regression!)*

### Step 1: Linear Score ($z$)
Just like Linear Regression, compute a linear weighted sum:
$$z = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p = \beta_0 + \mathbf{w}^T\mathbf{x}$$
Here, $z$ can range anywhere from $-\infty$ to $+\infty$.

### Step 2: Squash via the Sigmoid (Logistic) Function
Pass $z$ into the **Sigmoid Function $\sigma(z)$**:
$$\hat{p} = P(y = 1 \mid \mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

```text
  Probability σ(z)
   1.0 ┼                         . . . . . . .  (Approaches 1 as z → +∞)
       │                     . '
   0.5 ┼ ─ ─ ─ ─ ─ ─ ─ ─ ─ * ─ ─ ─ ─ ─ ─ ─ ─ ─  (At z = 0, σ(0) = 0.5)
       │                 . '
   0.0 ┼ . . . . . . . '                        (Approaches 0 as z → -∞)
       └───────────────────┼───────────────────▶ z = w^T x + b
                         z = 0
```

### Properties of Sigmoid (Exam Goldmine!)
- If $z = 0 \implies \sigma(0) = \frac{1}{1 + e^0} = \frac{1}{2} = \mathbf{0.5}$
- If $z \gg 0$ (very positive) $\implies e^{-z} \approx 0 \implies \sigma(z) \to \mathbf{1}$
- If $z \ll 0$ (very negative) $\implies e^{-z} \to \infty \implies \sigma(z) \to \mathbf{0}$
- Always strictly bounded in **$(0, 1)$**, so $\hat{p}$ is a valid **probability**!

> **Hinglish Intuition (Log-Odds & Sigmoid)**:  
> Linear equation `z = b0 + b1*x` ek aisi rubber ball hai jo minus infinity se plus infinity tak kahin bhi udti hai.  
> **Sigmoid function** ek **magic S-shaped funnel** hai jo kisi bhi bade ya chhote number `z` ko dabaa ke **`0` se `1` (0% se 100% probability)** ke beech fit kar deta hai!  
> Aur inverse me dekhein toh Logistic Regression actually **Log-Odds** ko linear maanta hai: $\ln\left(\frac{p}{1-p}\right) = \beta_0 + \mathbf{w}^T\mathbf{x}$.

---

## 3. Loss Function: Why Log-Loss (Binary Cross-Entropy) Instead of MSE?

If you plug Sigmoid inside Mean Squared Error (MSE), the error curve becomes **non-convex (wavy with local minima)**, so Gradient Descent gets stuck!

Instead, Logistic Regression minimizes **Log-Loss (Binary Cross-Entropy)**:
$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \Big[ y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i) \Big]$$

- If true $y = 1$ and model predicts $\hat{p} = 0.99 \implies -\ln(0.99) \approx 0.01$ (**tiny penalty**).
- If true $y = 1$ and model confidently predicts wrong $\hat{p} = 0.01 \implies -\ln(0.01) \approx 4.61$ (**massive penalty!**).

---

## 4. Decision Boundary & Probability Thresholds

Logistic Regression outputs a **probability** $\hat{p} \in (0, 1)$ (via `.predict_proba()`). To convert that probability into a final class label (`0` or `1`), we apply a **Decision Threshold ($T$)** (default $T = 0.5$):

$$\hat{y} = \begin{cases} 1 & \text{if } \hat{p} \ge T \\ 0 & \text{if } \hat{p} < T \end{cases}$$

### Why Do We Sometimes Change Threshold $T$ from `0.5`? (Important!)
- **Medical Cancer Screening (`T = 0.25` or `0.30`)**: Even a 30% chance of cancer is scary! Lowering the threshold catches more true patients (fewer missed diagnoses / False Negatives).
- **Spam Filter (`T = 0.80`)**: We NEVER want an important job offer email thrown into Spam! Raising the threshold flags an email as Spam only when the model is >80% sure.

*(At $T = 0.5$, $\sigma(z) = 0.5 \iff z = \beta_0 + \mathbf{w}^T\mathbf{x} = 0$, which defines a straight line/plane called the **Linear Decision Boundary** separating the two classes!)*

---

## 5. Step-by-Step Solved Exam Numerical

Suppose a trained Logistic Regression model for passing an exam is:
$$z = -2 + 0.8 \times \text{Hours\_Studied}$$

1. **Student A studies `5` hours**:
   - $z = -2 + 0.8(5) = -2 + 4 = +2.0$
   - $\hat{p} = \frac{1}{1 + e^{-2.0}} = \frac{1}{1 + 0.1353} = \mathbf{0.8808}$ (88.1% chance of Pass)
   - With default threshold $0.5$: $0.8808 \ge 0.5 \implies$ **Predicted Class = `1` (Pass)**.

2. **Student B studies `1` hour**:
   - $z = -2 + 0.8(1) = -1.2$
   - $\hat{p} = \frac{1}{1 + e^{1.2}} = \frac{1}{1 + 3.3201} = \mathbf{0.2315}$ (23.2% chance of Pass)
   - With default threshold $0.5$: $0.2315 < 0.5 \implies$ **Predicted Class = `0` (Fail)**.

---

## 6. Clean `scikit-learn` Implementation (`.predict()` vs `.predict_proba()`)

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

X, y = make_classification(n_samples=200, n_features=4, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = make_pipeline(StandardScaler(), LogisticRegression())
clf.fit(X_train, y_train)

# 1. Hard class labels (0 or 1 at default threshold 0.5)
y_pred = clf.predict(X_test)
print("Test Accuracy:", round(accuracy_score(y_test, y_pred), 4))  # 0.875

# 2. Raw probabilities: [P(class=0), P(class=1)]
probs = clf.predict_proba(X_test)[:, 1]   # Probability of Class 1

# 3. Custom threshold (e.g., strict 0.75 instead of 0.5)
custom_preds = (probs >= 0.75).astype(int)
```

> **Exam Note**: For Multi-Class problems (3+ classes like Cat / Dog / Bird), Logistic Regression generalizes Sigmoid to the **Softmax** function (outputs probabilities across all classes summing to `1.0`).

---

## 7. Pros, Cons & When to Use

| Pros | Cons |
|---|---|
| Fast, lightweight, outputs calibrated **probabilities** | Assumes a **linear decision boundary** (fails on XOR / circular patterns unless polynomial features are added) |
| Easy to interpret feature weights (log-odds direction) | Sensitive to outliers & unscaled features (`C` regularization applies by default!) |
| Great baseline before trying Trees / Random Forests | Cannot automatically learn complex feature interactions |

---

## 8. Exam, Lab & Viva Rapid-Fire Q&A

**Q1. Why is it called "Logistic Regression" if it performs Classification?**  
- Because it starts with a linear regression score ($z = \beta_0 + \mathbf{w}^T\mathbf{x}$) to model log-odds, and then wraps it in the **Logistic (Sigmoid)** function to output probabilities between `0` and `1` for class assignment.

**Q2. What happens to $\sigma(z)$ when $z = 0$, $z \to +\infty$, and $z \to -\infty$?**  
- $z = 0 \implies 0.5$; $z \to +\infty \implies 1$; $z \to -\infty \implies 0$.

**Q3. Why can't we use Linear Regression directly for binary `{0, 1}` classification?**  
- Linear regression outputs unbounded values ($<0$ or $>1$) rather than valid probabilities, and extreme outlier points pull the line and distort the cutoff boundary.

**Q4. Differentiate between `.predict(X)` and `.predict_proba(X)` in Scikit-Learn.**  
- `.predict(X)` returns the discrete predicted class label (`0` or `1`, using threshold `0.5`).  
- `.predict_proba(X)` returns a 2D array containing exact class probabilities `[P(y=0), P(y=1)]` for every sample, allowing custom decision thresholds.

**Q5. Why does Logistic Regression minimize Log-Loss instead of MSE?**  
- With a non-linear Sigmoid function, MSE produces a non-convex loss surface with flat plateaus and local minima, whereas Log-Loss guarantees a smooth **convex** bowl with one global minimum.
