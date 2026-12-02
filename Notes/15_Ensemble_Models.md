# 15. Ensemble Models (Bagging, Boosting & Voting)

> **Prerequisites**: [08_Overfitting_Underfitting_Bias_Variance.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/08_Overfitting_Underfitting_Bias_Variance.md) & [14_Decision_Trees.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/14_Decision_Trees.md)  
> **Why This Matters in ML**: A single Decision Tree is unstable and overfits easily, while a very shallow tree underfits. **Ensemble Learning** solves both problems by combining dozens or hundreds of "weak" models into one ultra-accurate, stable "strong" team — powering almost every Kaggle-winning tabular solution!

---

## 1. Problem & Motivation: The Wisdom of the Crowd

Imagine you have a tough medical case:
- Would you blindly trust **1 junior doctor** who might make a silly mistake or panic?
- Or would you ask **100 independent doctors** and take their **majority vote**?

Even if each individual model is slightly flawed (say, 70% accurate), combining many **diverse, independent** models cancels out individual random mistakes and shoots accuracy much higher!

> **Hinglish Intuition**:  
> KBC me jab contestant ek mushkil sawal pe phans jata hai, toh wo **"Audience Poll"** lifeline leta hai!  
> Koi 1 audience member galat ho sakta hai, par jab **500 logo ka collective vote** liya jata hai, toh random galtiyan aapas me cancel ho jati hain aur sahi answer milne ka chance skyrocket ho jata hai! **Yahi Ensemble Learning hai!**

---

## 2. The Three Core Ensemble Strategies

### 1. Bagging (Bootstrap Aggregating) $\rightarrow$ Fixes Overfitting!
- **How It Works**:
  1. Create $B$ different training subsets by **random sampling with replacement** (**Bootstrap Sampling**) from the original dataset.
  2. Train $B$ **high-variance models** (like deep Decision Trees) **independently in PARALLEL**.
  3. Combine predictions by **Majority Vote** (Classification) or **Average** (Regression).
- **Primary Goal**: **Reduces Variance** (tames overfitting without hurting bias!).
- **Classic Example**: `BaggingClassifier`, **Random Forest**.

### 2. Boosting $\rightarrow$ Fixes Underfitting!
- **How It Works**:
  1. Start with a simple weak learner (e.g., a shallow 1-level Decision Tree called a **Decision Stump**).
  2. Train the next model **SEQUENTIALLY** — specifically focusing harder on the samples the previous model got **wrong**!
     - **AdaBoost**: Increases the *weight* of misclassified rows so the next tree pays extra attention to them.
     - **Gradient Boosting (GBM / XGBoost)**: Fits each new tree to the **residual errors** ($y - \hat{y}$) left behind by the previous trees!
  3. Combine all models via a **weighted sum**.
- **Primary Goal**: **Reduces Bias** (turns weak underfitters into a powerhouse!).
- **Classic Examples**: **AdaBoost, Gradient Boosting, XGBoost, LightGBM**.

### 3. Voting & Stacking (Combining Different Model Families!)
Trains *completely different* algorithms on the same dataset (e.g., `LogisticRegression` + `KNN` + `DecisionTree`):
- **Hard Voting**: Each model votes for a class (`0` or `1`); majority label wins.
- **Soft Voting**: Averages each model's **predicted probability** (`.predict_proba()`) and picks the highest average! *(Soft voting is usually superior because confident models carry stronger weight.)*
- **Stacking**: Uses a final "meta-model" (like Logistic Regression) trained to learn *which* base models to trust!

---

## 3. Bagging vs Boosting (Guaranteed Exam Comparison Table!)

| Feature | Bagging (Bootstrap Aggregating) | Boosting |
|---|---|---|
| **Training Order** | **Parallel** (models are completely independent) | **Sequential** (each model learns from previous errors) |
| **Base Learners Usually** | Deep / Complex trees (**Low Bias, High Variance**) | Shallow / Weak stumps (**High Bias, Low Variance**) |
| **Main Error Reduced** | **Reduces Variance** (fixes Overfitting) | **Reduces Bias** (fixes Underfitting) |
| **Data Sampling** | Uniform random bootstrap **with replacement** | Re-weights hard samples or fits previous **residuals** |
| **Overfitting Risk** | Very low even with more trees | Can overfit noisy outliers if too many trees are added |
| **Famous Algorithms** | **Random Forest**, Bagged Trees | **AdaBoost, Gradient Boosting, XGBoost** |

> **Hinglish Memory Trick**:  
> - **B**agging = **B**hai-bhai parallel kaam karte hain $\rightarrow$ **Variance (Overfit)** kam karta hai.  
> - **Boo**sting = Ek galti karta hai, agla uski galti sudharta hai (**Relay Race**) $\rightarrow$ **Bias (Underfit)** kam karta hai!

---

## 4. Solved Numerical: Hard Voting vs Soft Voting

Suppose 3 classifiers predict probabilities for Class `1` (`Pass`) on a student:
- Model A (Logistic Regression): $P(1) = 0.45 \implies$ predicts **`0`**
- Model B (KNN): $P(1) = 0.48 \implies$ predicts **`0`**
- Model C (Decision Tree): $P(1) = 0.99 \implies$ predicts **`1`**

1. **Hard Voting**: Votes are `[0, 0, 1]` $\implies$ Class **`0`** wins (`2` votes vs `1`).
2. **Soft Voting**: Average $P(1) = \frac{0.45 + 0.48 + 0.99}{3} = \frac{1.92}{3} = \mathbf{0.64} \ge 0.50 \implies$ Class **`1`** wins!

*Why Soft Voting won*: Models A & B were borderline (`45%` and `48%`), whereas Model C was `99%` certain! Soft voting preserves confidence levels.

---

## 5. Verified `scikit-learn` Demo (Single Tree vs Bagging vs Boosting vs Voting)

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier, VotingClassifier

X, y = make_moons(n_samples=300, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 1. Single Tree baseline
dt = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)

# 2. Bagging (100 parallel trees)
bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=42).fit(X_train, y_train)

# 3. Gradient Boosting (100 sequential trees)
gb = GradientBoostingClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)

# 4. Soft Voting across 3 different algorithm families
voting = VotingClassifier(
    estimators=[
        ("lr",  make_pipeline(StandardScaler(), LogisticRegression())),
        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(5))),
        ("dt",  DecisionTreeClassifier(max_depth=4, random_state=42)),
    ],
    voting="soft"
).fit(X_train, y_train)

print("Single Tree Test Acc      :", round(dt.score(X_test, y_test), 4))      # 0.8667
print("Bagging (100 trees) Acc   :", round(bag.score(X_test, y_test), 4))     # 0.8933
print("Gradient Boosting Acc     :", round(gb.score(X_test, y_test), 4))      # 0.8800
print("Soft Voting Ensemble Acc  :", round(voting.score(X_test, y_test), 4))  # 0.8533
```

---

## 6. Exam, Lab & Viva Rapid-Fire Q&A

**Q1. What is Ensemble Learning, and why do ensembles usually outperform a single model?**  
- Ensemble Learning combines predictions from multiple base models ("weak learners") into one "strong learner". Averaging/voting across diverse models reduces individual errors (variance or bias) and generalizes far better.

**Q2. Differentiate between Bagging and Boosting.**  
- **Bagging** trains independent models in **parallel** on bootstrapped subsets to **reduce variance** (prevent overfitting).  
- **Boosting** trains weak models **sequentially**, where each model focuses on fixing errors of the previous models to **reduce bias** (prevent underfitting).

**Q3. Why is diversity among base models critical for an Ensemble?**  
- If all 100 models are identical and make the exact same mistakes, voting does nothing! Models must see different data subsets (Bagging), different features (Random Forest), or use different algorithms (Voting/Stacking).

**Q4. Difference between Hard Voting and Soft Voting?**  
- **Hard Voting** counts predicted discrete class labels and picks the majority class.  
- **Soft Voting** averages predicted class probabilities (`predict_proba`) and selects the class with the highest average probability.

**Q5. Which ensemble method is safer against noisy labels / outliers — Bagging or Boosting?**  
- **Bagging**, because Boosting keeps increasing weights on misclassified noisy outliers, potentially forcing the sequence to overfit noise!
