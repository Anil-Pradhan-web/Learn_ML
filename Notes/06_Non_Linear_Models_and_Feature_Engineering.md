# 06. Non-Linear Models & Feature Engineering

> **Prerequisites**: [05_Prediction_Problems_Using_Regression.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/05_Prediction_Problems_Using_Regression.md)  
> **Why This Matters in ML**: Real-world data rarely follows a perfectly straight line — exam scores eventually plateau after many study hours, and stopping distance grows with the square of car speed. **Feature Engineering** and **Polynomial Regression** let us capture curves and extract hidden signal from raw columns before moving to heavier algorithms.

---

## 1. Problem & Motivation: Why Straight Lines Fail

Suppose a car's braking distance increases quadratically with speed ($\text{Distance} \propto \text{Speed}^2$), or house prices curve differently for tiny vs luxury mansions.

If you force a straight line ($\hat{y} = \beta_0 + \beta_1 x$) onto a clearly curved dataset:
- Both **training error** and **testing error** remain high (**Underfitting / High Bias**).
- The residual plot shows a distinct **U-shape or inverted-U curve** instead of random noise around zero.

**Two Powerful Solutions**:
1. **Polynomial Regression**: Generate powers ($x^2, x^3$) and interaction terms ($x_1 x_2$) so the model can bend smoothly.
2. **Feature Engineering & Feature Selection**: Transform raw columns into smarter signals and drop noisy/redundant columns.

---

## 2. Polynomial Regression (Hard Topic Simplified)

### Core Concept (Simple English)
**Polynomial Regression** extends Linear Regression by adding higher-degree powers of the original features as new input columns:

$$\hat{y} = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3 + \dots + \beta_d x^d$$

### The Classic Interview Paradox: *Is Polynomial Regression a Linear Model?*
**YES!** Look closely at the equation:
- It is **non-linear in the input $x$** (so the plotted curve bends like a parabola or S-curve).
- It is still **LINEAR in the weights/parameters $\beta_0, \beta_1, \beta_2$**!

Because $\beta_0, \beta_1, \beta_2$ never get squared or multiplied together, Scikit-Learn doesn't even have a separate `PolynomialRegression` class — you simply transform $X$ using `PolynomialFeatures` and feed it to the exact same `LinearRegression()`!

> **Hinglish Intuition**:  
> Socho ek darzi (tailor) sirf **seedha scale** se line khinch sakta hai (`LinearRegression`). Tumne kagaz pe do columns diye: `x` aur ek naya fake column `z = x^2`. Darzi ko lagta hai wo abhi bhi seedhi line (`b0 + b1*x + b2*z`) hi calculate kar raha hai — par jab tum usko original `x` ke against graph pe plot karte ho, wo ek **beautiful curve** ban jata hai!  
> **Yahi magic `PolynomialFeatures` karta hai**: wo `x` se `x^2, x^3` columns bana ke `LinearRegression` ko de deta hai!

---

## 3. Feature Explosion & Picking the Right Degree ($d$)

### How Many Features Does `PolynomialFeatures` Generate?
With **1 feature** $[x]$ and `degree=3`:
$$[x] \longrightarrow [x, \; x^2, \; x^3] \quad (3 \text{ features})$$

With **2 features** $[x_1, x_2]$ and `degree=2`, it also creates **Interaction Terms** ($x_1 \cdot x_2$):
$$[x_1, x_2] \longrightarrow [x_1, \; x_2, \; x_1^2, \; x_1 x_2, \; x_2^2] \quad (5 \text{ features})$$

**Warning — Combinatorial Explosion**: If you have $p = 10$ features and set `degree=4`, the number of generated columns explodes from $10$ to $\mathbf{1{,}000}$!

### Choosing the Degree: Underfitting vs Sweet Spot vs Overfitting (Assignment 2 Key Lesson!)
| Polynomial Degree | Behavior on Training Data | Behavior on Unseen Test Data | Diagnosis |
|---|---|---|---|
| **Degree 1 (Straight Line)** | High Training MSE | High Testing MSE | **Underfitting** (too simple) |
| **Degree 2 (Quadratic)** | Low Training MSE | **Lowest Testing MSE** (highest Test $R^2$) | **Optimal Fit (Sweet Spot!)** |
| **Degree 3 / 4+** | Training MSE drops near 0 | **Testing MSE explodes!** | **Overfitting** (memorizing noise) |

> **Exam Rule (from Assignment 2 Q4 & HA2)**:  
> *Does increasing polynomial degree ALWAYS improve performance on unseen data?*  
> **No!** Higher degrees increase model variance and cause wild boundary oscillations (**Runge's Phenomenon**). As degree increases past the sweet spot, Training MSE decreases while **Testing MSE rises sharply**.

---

## 4. Feature Engineering: Creating Smarter Inputs

> *"Applied Machine Learning is basically Feature Engineering."* — Andrew Ng

**Feature Engineering** is the art of transforming raw data into better predictors using domain knowledge so even simple models perform accurately.

### 1. Creating Domain-Specific Composite Features
- **Sums / Aggregates**: In Assignment 2, we combined two study habits:
  $$\text{Academic\_Activity} = \text{Practice\_Tests} + \text{Assignments\_Completed}$$
- **Ratios**: In Assignment 1, `Profit_per_Sale = Profit / Sales` (measures efficiency per unit). Or in real estate: `Price_per_sqft`, `Rooms_per_Floor`.
- **Interaction Features**: `Study_Hours * Attendance_Rate` captures combined effect (high study hours *plus* high attendance amplifies marks).

### 2. Handling Skewed Numerical Data (Log Transform)
Income and house prices are often **right-skewed** (most houses ₹30L–₹80L, a few mansions ₹50 Cr). Applying `np.log1p(x)` compresses extreme tails and makes relationships much more linear.

### 3. Encoding Categorical Features (Text $\rightarrow$ Numbers)
ML models only understand numbers, never strings like `"Red"`, `"Blue"`, `"Green"`.

| Technique | How It Works | Use When... | Trap to Avoid! |
|---|---|---|---|
| **Label / Ordinal Encoding** | `"Low"->0`, `"Medium"->1`, `"High"->2` | Categories have a **natural order/rank** | **NEVER use on unordered cities!** Model will wrongly think `Mumbai (2) > Delhi (1)`. |
| **One-Hot Encoding (`pd.get_dummies`)** | Creates binary `0/1` column per category | Categories are **nominal (no order)** like `City` or `Color` | Drop 1 dummy column (`drop_first=True`) in Linear Regression to avoid the **Dummy Variable Trap** (perfect multicollinearity). |

> **Hinglish Example (Label vs One-Hot Trap)**:  
> Agar `Size` me `Small, Medium, Large` hai toh `0, 1, 2` bilkul sahi hai kyunki order matter karta hai (**Ordinal**).  
> Par agar `City` me `Delhi=0, Mumbai=1, Pune=2` kar doge, toh Linear Regression equation sochegi: *"Delhi + Mumbai = 0 + 1 = 1 = Mumbai, aur Pune, Delhi se double bada hai!"* — ye completely nonsense math hai! Isliye bina order wale text ke liye hamesha **One-Hot Encoding** lagao.

---

## 5. Correlation-Based Feature Selection (Assignment 2 Workflow)

More features is **not** always better! Irrelevant or duplicate features add noise and destabilize weights. Follow this clean 2-step correlation filter (used in Assignment 2 Q2):

1. **Step 1 — Keep Only Relevant Features**:
   Compute Pearson correlation $|r|$ between every feature and the Target (`Final_Score`). Keep features with strong signal, e.g., **$|r| \ge 0.40$**; drop weak/noisy features (like `Sleep_Hours` if $|r| \approx 0.05$).
2. **Step 2 — Remove Multicollinearity (Redundant Pairs)**:
   Check pairwise correlation among input features. If two features have **$|r| \ge 0.70$** (e.g., `Practice_Tests` and `Mock_Exams_Taken` move identically):
   - Compare their correlation with the Target.
   - **Keep** the one with higher $|r|$ with Target; **drop** the redundant duplicate!

---

## 6. Clean `scikit-learn` Implementation (`Pipeline`)

Always wrap `PolynomialFeatures` and `LinearRegression` inside `make_pipeline()` so transformations stay synchronized cleanly on train and test data!

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score

# Generate non-linear curved dataset: y = 2x^2 + 3x + 5 + noise
np.random.seed(42)
X = np.linspace(-3, 3, 25).reshape(-1, 1)
y = 2 * (X[:, 0] ** 2) + 3 * X[:, 0] + 5 + np.random.normal(0, 2.0, 25)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Compare Degree 1 (Underfit) vs Degree 2 (Optimal) vs Degree 10 (Overfit)
for deg in [1, 2, 10]:
    # include_bias=False because LinearRegression already computes intercept_
    model = make_pipeline(PolynomialFeatures(degree=deg, include_bias=False), LinearRegression())
    model.fit(X_train, y_train)
    
    train_mse = mean_squared_error(y_train, model.predict(X_train))
    test_mse  = mean_squared_error(y_test, model.predict(X_test))
    test_r2   = r2_score(y_test, model.predict(X_test))
    print(f"Degree {deg:2d} -> Train MSE: {train_mse:6.2f} | Test MSE: {test_mse:6.2f} | Test R^2: {test_r2:.4f}")

# Output:
# Degree  1 -> Train MSE:  35.73 | Test MSE:  61.32 | Test R^2: 0.1393  (Underfitting!)
# Degree  2 -> Train MSE:   3.13 | Test MSE:   1.89 | Test R^2: 0.9735  (Best Fit!)
# Degree 10 -> Train MSE:   1.93 | Test MSE:  11.50 | Test R^2: 0.8385  (Overfitting!)
```

> **Code Tip**: Notice `include_bias=False` in `PolynomialFeatures`. If you leave `include_bias=True` (default), it adds a constant column of all `1`s, which is redundant because `LinearRegression()` already adds its own intercept term ($\beta_0$).

---

## 7. Pros, Cons & When to Use

| Pros | Cons |
|---|---|
| Captures complex curves using fast linear math | Higher degrees quickly **overfit** and blow up on outliers |
| Domain features (`Ratios`, `Sums`) often boost accuracy more than switching algorithms | High feature count causes **curse of dimensionality** / feature explosion |
| Removes noise & multicollinearity via feature selection | Extrapolation outside the training range is dangerous (high-degree curves shoot to $\pm\infty$) |

---

## 8. Exam, Lab & Viva Rapid-Fire Q&A

**Q1. Why is Polynomial Regression still considered a "Linear" model in Machine Learning?**  
- Linearity in regression refers to the **model parameters/weights ($\beta_0, \beta_1, \beta_2$)**, not the input variable $x$. Even though $x^2$ and $x^3$ create curved plots, the prediction $\hat{y} = \beta_0 + \beta_1 x + \beta_2 x^2$ is still a linear combination of the weights $\beta$.

**Q2. What is Multicollinearity, and how do you handle it using correlation analysis?**  
- Multicollinearity occurs when two or more input features are strongly correlated with each other (e.g., $|r| \ge 0.70$), carrying redundant information and making regression coefficients unstable. Handle it by retaining the feature with stronger target correlation and dropping the redundant feature.

**Q3. Why should you NEVER use Label Encoding (`0, 1, 2`) for unordered categorical data like `Country` in Linear Regression?**  
- Because Label Encoding tricks the mathematical equation into thinking `Country 2` is twice as big as `Country 1`. Use **One-Hot Encoding** (`pd.get_dummies(..., drop_first=True)`) instead.

**Q4. If Degree 4 achieves `Train MSE = 0.05` and `Test MSE = 48.2`, while Degree 2 has `Train MSE = 2.1` and `Test MSE = 2.4`, which model should you deploy?**  
- **Degree 2!** Degree 4 is severely **overfitting** (memorized training noise and fails to generalize), whereas Degree 2 shows the lowest test error and minimal train-test gap.

**Q5. Why do we prefer `make_pipeline(PolynomialFeatures(...), LinearRegression())` instead of manually fitting `PolynomialFeatures` separately on train and test?**  
- A Pipeline automatically runs `.fit_transform()` on training data and strictly `.transform()` on test data in the exact same order, preventing bugs, column mismatches, and **data leakage**.
