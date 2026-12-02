# 04. Statistics & Probability for Machine Learning

> **Prerequisites**: Basic high-school algebra & [01_NumPy.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/01_NumPy.md)  
> **Why This Matters in ML**: Statistics helps us **summarize, clean, and understand historical data** (EDA, Outlier detection, Feature selection). Probability helps models **reason under uncertainty** (predicting the chance an email is spam or a student passes). Every ML cost function, Z-score scaler, and correlation matrix comes directly from this chapter.

---

## 1. Problem & Motivation: Statistics vs Probability in ML

| Aspect | Statistics | Probability |
|---|---|---|
| **Direction** | **Data $\rightarrow$ Model** (Past $\rightarrow$ Insights) | **Model $\rightarrow$ Data** (Rules $\rightarrow$ Future Predictions) |
| **Question Answered** | *"Given 1,000 houses, what is the average price and spread?"* | *"Given a 2,000 sqft house, what is the chance its price exceeds ₹1 Cr?"* |
| **ML Usage** | EDA, Outlier handling, Feature Scaling, Correlation filtering | Logistic Regression, Naive Bayes, Loss functions, Sampling |

> **Hinglish Intuition**:  
> - **Statistics** pichhle 10 saal ke IPL scores dekh ke batata hai ki average score 175 hai aur variation kitna hai.  
> - **Probability** us data ke base pe predict karta hai ki aaj ke match me team ke jeetne ka chance **72%** hai!

---

## 2. Descriptive Statistics & The Outlier Trap

### A. Measures of Central Tendency (Where is the "Center"?)

1. **Mean ($\mu$ or $\bar{x}$)**: Arithmetic average of all numbers.
   $$\bar{x} = \frac{1}{N}\sum_{i=1}^{N} x_i$$
   - **Trap**: **Highly sensitive to outliers!** One huge number drags the mean far away from typical values.
2. **Median**: The exact middle value after sorting the data in ascending order.
   - Odd $N$: middle element. Even $N$: average of the two middle elements.
   - **Strength**: **Robust to outliers!** Only depends on rank/order, not extreme values.
3. **Mode**: The most frequently occurring value (used mainly for **categorical** columns like `"City"`).

#### Exam Numerical Trap: Outlier Impact!
Suppose student scores are: `[35, 42, 44, 46, 48]`.
- $\text{Mean} = \frac{35+42+44+46+48}{5} = \mathbf{43.0}$
- $\text{Median} = \mathbf{44.0}$

Now add one outlier score `100` $\rightarrow$ `[35, 42, 44, 46, 48, 100]`:
- New $\text{Mean} = \frac{315}{6} = \mathbf{52.5}$ (**jumped by +9.5!**)
- New $\text{Median} = \frac{44+46}{2} = \mathbf{45.0}$ (**changed by only +1.0!**)

> **Exam Rule**: Whenever a question asks *"Which metric changes most on adding an extreme outlier?"* $\rightarrow$ Answer: **Mean**. When filling missing values in skewed data $\rightarrow$ Use **Median**.

---

### B. Measures of Dispersion (How "Spread Out" is the Data?)

1. **Variance ($\sigma^2$)**: Average squared distance of every point from the mean.
   $$\sigma^2 = \frac{1}{N} \sum_{i=1}^{N} (x_i - \mu)^2$$
   *(Note: Sample variance divides by $N - 1$ instead of $N$ — called Bessel's correction.)*
2. **Standard Deviation ($\sigma$)**: Square root of variance (brings units back to the original data!).
   $$\sigma = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (x_i - \mu)^2}$$
   - **Low $\sigma$**: Data points are tightly packed near the mean (consistent).
   - **High $\sigma$**: Data points are widely scattered (high variation).
3. **IQR (Interquartile Range)** for Outlier Detection:
   $$\text{IQR} = Q_3 - Q_1 \quad (75\text{th percentile} - 25\text{th percentile})$$
   Points below $Q_1 - 1.5 \times \text{IQR}$ or above $Q_3 + 1.5 \times \text{IQR}$ are flagged as **outliers**.

---

## 3. Covariance vs Pearson Correlation ($r$) (Hard Topic Simplified)

In ML (like Assignment 2), we need to know: *"Do two features move together?"*

### 1. Covariance
$$\text{Cov}(X, Y) = \frac{1}{N}\sum_{i=1}^{N}(x_i - \bar{x})(y_i - \bar{y})$$
- Positive $\rightarrow$ both increase together; Negative $\rightarrow$ one increases while the other decreases.
- **Problem**: Covariance depends on **units**! Measuring height in cm vs meters changes covariance by $100\times$, so you can't tell whether the relationship is strong or weak.

### 2. Pearson Correlation Coefficient ($r$)
Fixes covariance by dividing by the product of standard deviations ($\sigma_x \sigma_y$):
$$r = \frac{\sum_{i=1}^{N}(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2} \sqrt{\sum (y_i - \bar{y})^2}} = \frac{\text{Cov}(X, Y)}{\sigma_x \sigma_y}$$

- **Always bounded between $-1$ and $+1$** (unit-free!):
  - $r = +1$: Perfect positive linear line
  - $r = 0$: No *linear* relationship
  - $r = -1$: Perfect negative linear line

> **Hinglish Intuition**:  
> **Covariance** sirf direction batata hai (*saath badhte hain ya ulta?*), par scale ki wajah se size samajh nahi aata.  
> **Correlation ($r$)** usko normalize karke **$-1$ se $+1$ ke percentage meter** me la deta hai!  
> - **Assignment 2 Rule**:  
>   - Feature vs Target me $|r| \ge 0.40$ $\rightarrow$ **Strong useful feature**!  
>   - Feature vs Feature me $|r| \ge 0.70$ $\rightarrow$ **Multicollinearity (Redundant duplicate feature)** — dono me se ek ko drop karo!

### Two Huge Correlation Traps!
1. **Correlation $\neq$ Causation**: Ice cream sales and drowning incidents have high positive $r$, not because ice cream causes drowning, but because **summer heat** causes both!
2. **Pearson $r$ ONLY measures LINEAR relationships**: For a symmetric U-curve $y = x^2$ on $[-3, 3]$, Pearson $r = 0$ even though $y$ is 100% determined by $x$!

---

## 4. Probability Essentials & Bayes' Theorem (Hard Topic Simplified)

### Core Building Blocks
- **Sample Space ($S$)**: Set of all possible outcomes (e.g., rolling a die: $\{1, 2, 3, 4, 5, 6\}$).
- **Probability**: $0 \le P(A) \le 1$, and $\sum P(\text{all outcomes}) = 1$.
- **Independent Events**: Knowing $B$ gives zero clue about $A$ $\implies P(A \cap B) = P(A) \cdot P(B)$.
- **Conditional Probability $P(A \mid B)$**: Probability of event $A$ happening **given that $B$ has already happened**:
  $$P(A \mid B) = \frac{P(A \cap B)}{P(B)}$$

### Bayes' Theorem (Foundation of Naive Bayes & Probabilistic ML)
Allows us to flip conditional probabilities — updating our **Prior** belief after observing new **Evidence**:

$$P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}$$

- **$P(A)$ (Prior)**: Initial belief before seeing evidence (e.g., 20% of all emails are Spam).
- **$P(B \mid A)$ (Likelihood)**: How likely is the evidence `"FREE"` inside Spam emails?
- **$P(B)$ (Evidence / Marginal)**: Overall chance of seeing `"FREE"` in any email.
- **$P(A \mid B)$ (Posterior)**: Updated probability that an email is Spam *given* it contains `"FREE"`.

> **Hinglish Intuition**:  
> Maan lo tumhe shak hai ki dost ne party bunk kari (`P(Bunk) = 30%`, ye **Prior** hai).  
> Phir tumne uski Instagram story pe Goa beach dekha (ye naya **Evidence** hai).  
> **Bayes' Theorem** purane shak + naye evidence ko combine karke tumhara updated confidence (**Posterior**) nikalta hai: *"Ab 95% pakka hai usne bunk maara!"*

### Solved Exam Numerical (Spam Filter)
- 20% of emails are Spam $\implies P(\text{Spam}) = 0.20$, $P(\text{Ham}) = 0.80$.
- 70% of Spam emails contain `"Offer"` $\implies P(\text{"Offer"} \mid \text{Spam}) = 0.70$.
- 10% of Normal (Ham) emails contain `"Offer"` $\implies P(\text{"Offer"} \mid \text{Ham}) = 0.10$.
- **Find**: $P(\text{Spam} \mid \text{"Offer"})$?

**Step 1 — Total Probability of Evidence $P(\text{"Offer"})$**:
$$P(\text{"Offer"}) = (0.70 \times 0.20) + (0.10 \times 0.80) = 0.14 + 0.08 = 0.22$$

**Step 2 — Apply Bayes' Theorem**:
$$P(\text{Spam} \mid \text{"Offer"}) = \frac{0.70 \times 0.20}{0.22} = \frac{0.14}{0.22} \approx \mathbf{0.636 \; (63.6\%)}$$

---

## 5. Important Probability Distributions in ML

1. **Uniform Distribution**: Every outcome in $[a, b]$ is equally likely (flat rectangle). Example: `np.random.uniform(1, 10)`.
2. **Normal (Gaussian) Distribution**: Symmetric **bell curve** defined by Mean ($\mu$) and Standard Deviation ($\sigma$).
   - **68 – 95 – 99.7 Empirical Rule**:
     - **~68%** of data lies within $\mu \pm 1\sigma$
     - **~95%** of data lies within $\mu \pm 2\sigma$
     - **~99.7%** of data lies within $\mu \pm 3\sigma$
3. **Z-Score (Standardization Formula)**: Tells how many standard deviations away a data point $x$ is from the mean:
   $$z = \frac{x - \mu}{\sigma}$$
   *(This exact formula becomes **StandardScaler** in ML Feature Scaling!)*

---

## 6. Python Verification Code

```python
import numpy as np
import pandas as pd

scores = np.array([35, 42, 44, 46, 48])
scores_with_outlier = np.array([35, 42, 44, 46, 48, 100])

print("Normal  -> Mean:", np.mean(scores), "Median:", np.median(scores))
print("Outlier -> Mean:", np.mean(scores_with_outlier), "Median:", np.median(scores_with_outlier))
print("Std Dev (Normal):", round(np.std(scores), 2))

# Pearson Correlation example
hours = np.array([2, 4, 6, 8, 10])
marks = np.array([45, 55, 68, 82, 95])
r = np.corrcoef(hours, marks)[0, 1]
print("Pearson r:", round(r, 4))
```

---

## 7. Exam, Lab & Viva Rapid-Fire Q&A

**Q1. If an extreme outlier is added to a dataset, which measure changes significantly — Mean or Median?**  
- **Mean** changes drastically because it sums every value. **Median** barely shifts because it depends only on the middle rank/position.

**Q2. What is the difference between Variance and Standard Deviation?**  
- **Variance ($\sigma^2$)** is in **squared units** (e.g., $\text{rupees}^2$), making it hard to interpret directly. **Standard Deviation ($\sigma = \sqrt{\sigma^2}$)** brings the spread back into the **original units** of the data.

**Q3. Why do we prefer Pearson Correlation ($r$) over Covariance when selecting ML features?**  
- Covariance is unbounded and changes when feature units change (cm vs m). Pearson correlation normalizes it to **$[-1, +1]$**, making feature strength directly comparable across different units.

**Q4. If Pearson correlation $r = 0$ between $X$ and $Y$, does it mean $X$ and $Y$ are completely independent?**  
- **No!** Pearson $r = 0$ only means there is **no linear** relationship. There can still be a strong **non-linear** relationship (such as $y = x^2$).

**Q5. What is the Z-score of a data point, and how is it used in ML?**  
- $z = \frac{x - \mu}{\sigma}$ measures how many standard deviations $x$ is above or below the mean. In ML, it is used for **Standardization (`StandardScaler`)** and **Outlier detection** (points with $|z| > 3$ are usually outliers).
