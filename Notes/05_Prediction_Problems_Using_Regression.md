# 05. Prediction Problems Using Regression

> **Prerequisites**: [01_NumPy.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/01_NumPy.md), [02_Pandas.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/02_Pandas.md), [04_Statistics_and_Probability.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/04_Statistics_and_Probability.md)  
> **Why This Matters in ML**: Regression is the foundation of Supervised Machine Learning. Almost every prediction problem with a **numerical (continuous) answer** — predicting house prices, student marks, stock revenue, or temperature — starts with Linear Regression. Understanding its cost function, gradient descent, and error metrics prepares you for every advanced model (including Neural Networks!).

---

## 1. Problem & Motivation: What is a Regression Problem?

In **Classical Programming**, a human writes fixed rules (`Rules + Data -> Output`). For complex problems like *"Predict a house's selling price from its area, location, and age"*, writing manual `if-else` rules is impossible because thousands of subtle patterns exist.

**Supervised Machine Learning** flips this around:
$$\text{Historical Data } (X) + \text{Known Answers } (y) \xrightarrow{\text{Training}} \text{Learned Model } f(x)$$

### Regression vs Classification (Quick Check)
- **Regression**: Target variable $y$ is a **continuous number** (e.g., Price = `62.5 Lakhs`, Score = `84.3`, Salary = `₹12.4 LPA`).
- **Classification**: Target variable $y$ is a **discrete category/label** (e.g., `Pass`/`Fail`, `Spam`/`Not Spam`).

> **Hinglish Intuition**:  
> Agar question poochhe **"Kitna?"** (Kitne marks aayenge? Kitne lakh ka ghar hai?) $\rightarrow$ **Regression**.  
> Agar question poochhe **"Kaunsa?"** (Pass hoga ya Fail? Ye photo Cat hai ya Dog?) $\rightarrow$ **Classification**.

---

## 2. Mathematical Dataset Formulation (Exam Standard)

Before writing any equation, you must know the standard ML notation for a dataset (frequently asked in assignments and exams):

- **$N$**: Total number of data samples (rows).
- **$p$**: Total number of input features (columns).
- **$\mathbf{x}_i \in \mathbb{R}^p$**: Input feature vector for the $i$-th sample.
- **$y_i \in \mathbb{R}$**: Actual target value for the $i$-th sample.
- **$\mathbf{X} \in \mathbb{R}^{N \times p}$**: 2D Feature / Design Matrix (all $N$ rows stacked).
- **$\mathbf{y} \in \mathbb{R}^N$**: 1D Target Vector.
- **$\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$**: Complete labeled dataset.

For example, in a customer spending dataset with 20,000 rows and 2 features (`Age`, `Income`), $\mathbf{X}$ has shape `(20000, 2)` and $\mathbf{y}$ has shape `(20000,)`.

---

## 3. Simple & Multiple Linear Regression

### A. Simple Linear Regression ($p = 1$ feature)
Fits the best-fitting **straight line** through the data:
$$\hat{y} = \beta_0 + \beta_1 x$$

- **$\hat{y}$** (*y-hat*): Model's predicted output.
- **$\beta_0$ (Intercept / Bias)**: Predicted value of $y$ when $x = 0$.
- **$\beta_1$ (Slope / Weight)**: Change in $\hat{y}$ when $x$ increases by $1$ unit.

*Example*: $\text{Price} = 12.5 + 0.055 \times \text{Area\_sqft}$ means base value is 12.5 Lakhs and every extra sq ft adds 0.055 Lakhs (₹5,500).

### B. Multiple Linear Regression ($p \ge 2$ features)
Fits a flat **hyperplane** using multiple features simultaneously:
$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p = \beta_0 + \mathbf{w}^T \mathbf{x}$$

Here, each coefficient $\beta_j$ measures the effect of feature $x_j$ **while holding all other features constant**.

---

## 4. How the Model Learns: Residuals, Cost Function & Gradient Descent

### Step 1: Residuals (Prediction Errors)
For any single sample $i$, the vertical distance between the actual value and the model's line is called the **Residual ($e_i$)**:
$$e_i = y_i - \hat{y}_i$$
- Positive residual ($y_i > \hat{y}_i$): Model **under-predicted** (line is below point).
- Negative residual ($y_i < \hat{y}_i$): Model **over-predicted** (line is above point).

### Step 2: The Cost Function — Ordinary Least Squares (MSE)
We cannot just add raw residuals because positive and negative errors cancel out! Instead, we square them and take the average — creating the **Mean Squared Error (MSE) Cost Function**:
$$J(\beta_0, \beta_1) = \text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$
*(Note: Some textbooks use $\frac{1}{2N}$ so the `2` cancels out cleanly during differentiation.)*

**Goal of Training**: Find the values of $\beta_0, \beta_1, \dots, \beta_p$ that **minimize $J$**!

### Step 3: Two Ways to Find Optimal Weights

#### Method A: Normal Equation (Closed-Form Math — Used by Scikit-Learn's `LinearRegression`)
Solves $\nabla J = 0$ directly using linear algebra:
$$\boldsymbol{\beta} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$
- **Fast for small/medium $p$**, exact solution in one shot — no learning rate needed!
- **Slow** if number of features $p$ is huge (e.g., $p > 10{,}000$) because matrix inversion is $O(p^3)$.

#### Method B: Gradient Descent (Iterative — Used for Big Data & Deep Learning)
Start with random weights and repeatedly take downhill steps opposite to the slope (gradient):
$$\beta_j := \beta_j - \alpha \frac{\partial J}{\partial \beta_j}$$
where $\alpha$ is the **Learning Rate** (step size).

> **Hinglish Intuition (Gradient Descent & Learning Rate $\alpha$)**:  
> Socho tum ek andheri raat me pahadi (MSE hill) ke top par khade ho aur neeche valley (minimum error) tak pahunchna hai. Tum pair se zameen ki dhalan (gradient) check karte ho aur **neeche ki taraf ek kadam ($\alpha$)** badhate ho.  
> - Agar **$\alpha$ bohot chhota** hai: Chhote-chhote baby steps loge, subah ho jayegi par valley nahi milegi (slow convergence).  
> - Agar **$\alpha$ bohot bada** hai: Lamba jump maar ke valley ke us paar pahad pe chadh jaoge — error kam hone ke bajaye **diverge (explode)** ho jayega!

---

## 5. Core Assumptions & Pre-Fitting Checks

Linear Regression works reliably only when these assumptions roughly hold:
1. **Linearity**: The relationship between $X$ and $y$ is genuinely linear (check with scatter plots).
2. **Independence of Errors**: Observations/rows are independent of one another.
3. **Homoscedasticity**: Residuals have constant spread across all predicted values (no funnel/cone shape in residual plot).
4. **No Multicollinearity**: Input features are not near-duplicates of each other (otherwise coefficients $\beta_j$ become unstable!).

### Mandatory Pre-Fitting Code Checks (Exam Favorite)
1. **`X` must be 2D**: Shape `(N, p)` — not 1D `(N,)`.
2. **No `NaN` values**: Run `df.isnull().sum()` and impute/drop missing entries.
3. **Numeric features only**: Encode categorical strings (e.g., One-Hot Encoding) before calling `.fit()`.

---

## 6. Evaluation Metrics + Solved Numerical

How do we score a trained regression model on unseen test data?

| Metric | Formula | Units | Best For / Key Property |
|---|---|---|---|
| **MAE** (Mean Absolute Error) | $\frac{1}{N}\sum_{i=1}^{N} \lvert y_i - \hat{y}_i \rvert$ | Same as $y$ | Treats all errors linearly; **robust to outliers**. |
| **MSE** (Mean Squared Error) | $\frac{1}{N}\sum_{i=1}^{N} (y_i - \hat{y}_i)^2$ | $\text{Units}^2$ | Heavily penalizes large errors; smooth gradient for training. |
| **RMSE** (Root MSE) | $\sqrt{\frac{1}{N}\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$ | Same as $y$ | Standard error metric when **large mistakes are dangerous**. |
| **$R^2$ Score** (Coeff. of Determination) | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Unitless (`-∞` to `1.0`) | Tells **% of variance** in $y$ explained by the model. Closer to `1.0` is better! |

### Step-by-Step Solved Exam Numerical
Given actual values $y = [10, 20, 30, 40]$ and predicted values $\hat{y} = [12, 17, 29, 38]$ ($N = 4$):

1. **Compute Errors ($e_i = y_i - \hat{y}_i$)**:
   - $e_1 = 10 - 12 = -2 \implies |e_1| = 2, \; e_1^2 = 4$
   - $e_2 = 20 - 17 = +3 \implies |e_2| = 3, \; e_2^2 = 9$
   - $e_3 = 30 - 29 = +1 \implies |e_3| = 1, \; e_3^2 = 1$
   - $e_4 = 40 - 38 = +2 \implies |e_4| = 2, \; e_4^2 = 4$

2. **MAE**:
   $$\text{MAE} = \frac{2 + 3 + 1 + 2}{4} = \frac{8}{4} = \mathbf{2.0}$$

3. **MSE**:
   $$\text{MSE} = \frac{4 + 9 + 1 + 4}{4} = \frac{18}{4} = \mathbf{4.5}$$

4. **RMSE**:
   $$\text{RMSE} = \sqrt{4.5} \approx \mathbf{2.12}$$

5. **$R^2$ Score**:
   - Mean of actuals: $\bar{y} = \frac{10 + 20 + 30 + 40}{4} = 25$
   - Total Sum of Squares ($\text{SS}_{\text{tot}}$): $(10-25)^2 + (20-25)^2 + (30-25)^2 + (40-25)^2 = 225 + 25 + 25 + 225 = 500$
   - Residual Sum of Squares ($\text{SS}_{\text{res}}$): $\sum e_i^2 = 18$
   $$R^2 = 1 - \frac{18}{500} = 1 - 0.036 = \mathbf{0.964} \; (96.4\% \text{ variance explained})$$

> **Important $R^2$ Note**: Can $R^2$ ever be **negative**?  
> **Yes!** On test data, if a model performs *worse* than simply predicting the flat average $\bar{y}$ every time ($\text{SS}_{\text{res}} > \text{SS}_{\text{tot}}$), then $R^2 < 0$.

---

## 7. Clean `scikit-learn` Implementation

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("Simple_House_Price.csv")

# Feature matrix X (2D!) and Target vector y (1D)
X = df[["Area_sqft"]]
y = df["Price"]

# 80/20 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

print(f"Equation: Price = {model.intercept_:.2f} + {model.coef_[0]:.4f} * Area_sqft")

# Evaluate on unseen test set
y_pred = model.predict(X_test)
print("MAE :", round(mean_absolute_error(y_test, y_pred), 3))
print("MSE :", round(mean_squared_error(y_test, y_pred), 3))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 3))
print("R^2 :", round(r2_score(y_test, y_pred), 4))
```

---

## 8. Pros, Cons & When to Use

| Pros | Cons |
|---|---|
| Very fast to train; no complex tuning required | **Underfits** curved/non-linear relationships |
| Highly **interpretable** ($\beta_j$ explains feature impact) | Very **sensitive to outliers** (squared error blows up) |
| Works great as a strong baseline model | Breaks/becomes unstable under high **multicollinearity** |

---

## 9. Exam, Lab & Viva Rapid-Fire Q&A

**Q1. Why do we square residuals in MSE instead of simply taking their sum $\sum (y_i - \hat{y}_i)$?**  
- Positive and negative errors cancel each other out in a plain sum (a terrible model could get zero sum!). Squaring makes every error positive, penalizes big mistakes heavily, and gives a smooth curve whose derivative is easy to minimize.

**Q2. When should you prefer RMSE over MAE, and vice versa?**  
- Prefer **RMSE** when large prediction errors are especially costly/dangerous (squared penalty amplifies large errors). Prefer **MAE** when your dataset contains outliers that you do not want dominating the score.

**Q3. If `MAE = 4` and `RMSE = 15`, what does the huge gap between them tell you?**  
- Because RMSE squares errors before averaging, a big jump from `MAE = 4` to `RMSE = 15` means the model makes **a few very large outlier errors** on specific samples.

**Q4. Does Linear Regression require Feature Scaling (`StandardScaler`)?**  
- Strictly speaking, the closed-form OLS solution (`LinearRegression` in Scikit-Learn) gives the exact same predictions with or without scaling. However, **Gradient Descent** (like `SGDRegressor`) and **Regularized Regression** (Ridge/Lasso) *definitely* require feature scaling so all features converge smoothly on the same scale.

**Q5. What is a Residual Plot, and how do you know Linear Regression is a good fit from it?**  
- A Residual Plot graphs Residuals ($y - \hat{y}$) vs Predicted values ($\hat{y}$). If points scatter **randomly around 0 with no curve**, the linear assumption holds well.
