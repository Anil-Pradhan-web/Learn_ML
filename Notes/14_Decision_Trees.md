# 14. Decision Trees

> **Prerequisites**: [04_Statistics_and_Probability.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/04_Statistics_and_Probability.md) & [08_Overfitting_Underfitting_Bias_Variance.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/08_Overfitting_Underfitting_Bias_Variance.md)  
> **Why This Matters in ML**: Linear models try to draw one straight line across the entire world. **Decision Trees** mimic how humans actually think — asking a sequence of simple **`if-else` flowchart questions**! They handle non-linear data effortlessly, need **zero feature scaling**, and are the building blocks of **Random Forests & XGBoost**.

---

## 1. Problem & Motivation: Non-Linear Rules Without Scaling

Suppose a bank wants to approve a loan:
- *"If Age > 25 AND (Income > 50k OR Credit Score > 750), Approve!"*

No single straight line can cleanly draw an `AND / OR` box-shaped rule! A **Decision Tree** naturally carves data into rectangular regions by splitting one feature at a time.

### Anatomy of a Decision Tree
```text
                        [ Studied >= 5 hrs? ]        <── ROOT NODE (Best 1st split)
                          /               \
                        Yes                No
                        /                   \
                [ Class: PASS ]      [ Attendance >= 75%? ]  <── INTERNAL DECISION NODE
                (LEAF NODE)             /             \
                                      Yes              No
                                      /                  \
                              [ Class: PASS ]      [ Class: FAIL ]  <── LEAF NODES
```

- **Root Node**: Top node containing the entire training set; represents the **most informative feature split**.
- **Internal (Decision) Nodes**: Intermediate feature questions (`feature <= threshold`).
- **Branches / Edges**: Outcome of the condition (`True / False` or `Yes / No`).
- **Leaf (Terminal) Nodes**: Final endpoints where no more splits happen — holds the final **predicted class** (or average value in regression).

> **Hinglish Intuition**:  
> **Decision Tree** bilkul **"20 Questions"** game ya ek doctor ke diagnosis flowchart jaisa hai!  
> Doctor pehle sabse bada symptom poochhta hai: *"Bukhar hai?"* (Root Node). Agar Haan, toh agla question: *"Khansi bhi hai?"* (Internal Node). Last me decision de deta hai: *"Viral Fever"* (Leaf Node)!

---

## 2. How Does a Tree Choose the BEST Split? (Hard Topic Simplified)

At every node, the tree tests *every feature* and *every possible threshold*, asking:
> **"Which split creates the PUREST child nodes (groups containing mostly a single class)?"**

Think of **Impurity = Mixed-Up Chaos**:
- `[5 Pass, 0 Fail]` $\rightarrow$ **100% Pure! Impurity = `0`** (Best possible!).
- `[5 Pass, 5 Fail]` $\rightarrow$ **50/50 Mixed! Maximum Chaos!** (Worst possible!).

Two mathematical metrics measure impurity: **Entropy** and **Gini Impurity**.

---

### Metric 1: Entropy $H(S)$ & Information Gain ($IG$) *(Used in ID3 / C4.5)*

**Entropy** measures disorder/uncertainty in a node $S$ with $C$ classes:
$$H(S) = -\sum_{i=1}^{C} p_i \log_2(p_i)$$
- **Pure node** ($p_1 = 1, p_2 = 0$): $H = -(1 \log_2 1) = \mathbf{0.0}$
- **50/50 Mixed binary node** ($p_1 = 0.5, p_2 = 0.5$): $H = -(0.5 \log_2 0.5 + 0.5 \log_2 0.5) = \mathbf{1.0}$ (Maximum chaos!)

**Information Gain ($IG$)** measures how much **Entropy dropped** after splitting parent $S$ into children $S_v$:
$$IG(S, A) = H(S) - \sum_{v} \frac{|S_v|}{|S|} H(S_v)$$
*(The algorithm picks the split with the **HIGHEST Information Gain**!)*

---

### Metric 2: Gini Impurity *(Default in Scikit-Learn's CART Algorithm)*

Measures the probability of misclassifying a randomly chosen sample if labeled randomly according to the node's class distribution:
$$\text{Gini}(S) = 1 - \sum_{i=1}^{C} p_i^2$$

- **Pure node** ($p_1 = 1$): $\text{Gini} = 1 - 1^2 = \mathbf{0.0}$
- **50/50 Mixed binary node** ($p_1 = 0.5, p_2 = 0.5$): $\text{Gini} = 1 - (0.5^2 + 0.5^2) = 1 - 0.5 = \mathbf{0.5}$

> **Why is `criterion="gini"` the Scikit-Learn default instead of `entropy`?**  
> Both usually produce very similar trees, **but Gini has NO $\log_2$ calculation**, making it faster to compute on large datasets!

---

## 3. Step-by-Step Solved Exam Numerical

Suppose a Parent Node $S$ has **10 students**: **6 Pass**, **4 Fail** ($p_+ = 0.6, \; p_- = 0.4$).

### Step 1: Parent Impurity
- **Parent Gini**: $\text{Gini}(S) = 1 - (0.6^2 + 0.4^2) = 1 - (0.36 + 0.16) = \mathbf{0.48}$
- **Parent Entropy**: $H(S) = -(0.6 \log_2 0.6 + 0.4 \log_2 0.4) \approx \mathbf{0.9710}$

### Step 2: Split on `Studied_Well`
- **Left Child (`Yes` — 5 students)**: **5 Pass, 0 Fail** (100% Pure!)
  - $\text{Gini}(\text{Left}) = 1 - (1^2 + 0^2) = \mathbf{0.00}$
  - $H(\text{Left}) = \mathbf{0.00}$
- **Right Child (`No` — 5 students)**: **1 Pass, 4 Fail** ($p_+ = 0.2, \; p_- = 0.8$)
  - $\text{Gini}(\text{Right}) = 1 - (0.2^2 + 0.8^2) = 1 - (0.04 + 0.64) = \mathbf{0.32}$
  - $H(\text{Right}) = -(0.2 \log_2 0.2 + 0.8 \log_2 0.8) \approx \mathbf{0.7219}$

### Step 3: Weighted Child Impurity & Gain
- **Weighted Gini**: $\frac{5}{10}(0.00) + \frac{5}{10}(0.32) = \mathbf{0.16} \implies \text{Gini Gain} = 0.48 - 0.16 = \mathbf{0.32}$
- **Weighted Entropy**: $\frac{5}{10}(0.00) + \frac{5}{10}(0.7219) = \mathbf{0.3610} \implies \text{Information Gain} = 0.9710 - 0.3610 = \mathbf{0.6100}$

---

## 4. The Biggest Danger: Tree Overfitting & Pruning

If you leave a Decision Tree unrestricted (`max_depth=None`), it keeps splitting until **every single leaf has only 1 sample**!
- **Result**: **100% Training Accuracy**, massive deep tree (`depth = 15`), and terrible **Test Accuracy** because it memorized outliers (**High Variance / Overfitting**)!

### How Do We Stop Overfitting? $\rightarrow$ Pruning!

1. **Pre-Pruning (Early Stopping — Most Common!)**: Stop the tree *while* growing using hyperparameters:
   - `max_depth=3`: Stop growing deeper than 3 levels.
   - `min_samples_split=10`: Don't split a node unless it has at least 10 samples.
   - `min_samples_leaf=5`: Every final leaf must contain at least 5 samples (prevents isolated 1-point noise leaves!).
2. **Post-Pruning (Cost-Complexity Pruning)**: Grow the full deep tree first, then snip off weak bottom branches that barely improve accuracy (`ccp_alpha > 0` in Scikit-Learn).

> **Hinglish Intuition (Pruning)**:  
> Ek Decision Tree bina control ke ek aise **over-smart detective** ki tarah hai jo 1,000 rules bana ke har ek criminal ka naam aur shirt ka color tak ratta maar leta hai! **Pruning** ka matlab hai ped ki **faltu chhoti-chhoti tahniyon (branches) ko kaatna** taaki tree sirf main rules yaad rakhe aur naye cases par sahi chale!

### Bonus: Regression Trees (`DecisionTreeRegressor`)
Decision Trees can also predict continuous numbers! Instead of Gini/Entropy, splits minimize **MSE (Variance Reduction)**, and each leaf outputs the **Mean** of the training targets inside that leaf.

---

## 5. Verified `scikit-learn` Demo (Unpruned Overfit vs Pruned Tree)

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

X, y = make_moons(n_samples=250, noise=0.35, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 1. Unpruned Tree (memorizes noise!)
dt_full = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)

# 2. Pre-Pruned Tree (max_depth=3 prevents memorization!)
dt_pruned = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42).fit(X_train, y_train)

print(f"Full Tree (depth={dt_full.get_depth()}) -> Train: {dt_full.score(X_train, y_train):.2f} | Test: {dt_full.score(X_test, y_test):.2f}")
print(f"Pruned Tree (depth=3) -> Train: {dt_pruned.score(X_train, y_train):.2f} | Test: {dt_pruned.score(X_test, y_test):.2f}")

# Print human-readable if-else rules!
print("\nLearned Tree Rules:\n", export_text(dt_pruned, feature_names=["Feature_1", "Feature_2"]))

# Verified Output:
# Full Tree (depth=9) -> Train: 1.00 | Test: 0.85   (Overfitting!)
# Pruned Tree (depth=3) -> Train: 0.88 | Test: 0.89   (Better generalization!)
```

---

## 6. Pros, Cons & When to Use

| Pros | Cons |
|---|---|
| **No Feature Scaling needed!** Handles mixed scales natively | Single unpruned trees **overfit easily** (High Variance) |
| **White-box / Highly Interpretable**: Prints exact human `if-else` rules | **Unstable**: Small change in training data can create a completely different tree |
| Naturally learns **non-linear boundaries & feature interactions** | Creates blocky **axis-aligned** splits (struggles on smooth diagonal boundaries) |

*(Note: Because single trees have high variance, combining hundreds of trees together fixes instability — leading directly to **Random Forests & Ensemble Models**!)*

---

## 7. Exam, Lab & Viva Rapid-Fire Q&A

**Q1. Why do Decision Trees NOT require Feature Scaling (`StandardScaler` / `MinMaxScaler`)?**  
- Because trees make decisions using single-feature threshold comparisons (`Income <= 50,000`) rather than distances or dot products. Rescaling preserves the exact rank ordering of values, so the chosen split points behave identically.

**Q2. Compare Entropy vs Gini Impurity.**  
- Both measure node impurity (`0` = completely pure). For binary 50/50 split, **Entropy = `1.0`** while **Gini = `0.5`**. Gini is faster and the CART default because it avoids computing logarithms ($\log_2$).

**Q3. Why do unpruned Decision Trees suffer from High Variance (Overfitting)?**  
- Without stopping limits (`max_depth`, `min_samples_leaf`), a tree keeps dividing until every leaf holds only 1 training point, memorizing random noise and achieving 100% training score while failing on unseen test data.

**Q4. Differentiate Pre-Pruning vs Post-Pruning.**  
- **Pre-Pruning** stops tree growth early during training using limits like `max_depth` or `min_samples_split`.  
- **Post-Pruning** grows a full deep tree first and then trims back non-beneficial branches using validation performance or cost-complexity (`ccp_alpha`).

**Q5. How does a Decision Tree make predictions for Regression vs Classification?**  
- **Classification**: Splits maximize Information Gain / Gini reduction; leaf predicts **majority class**.  
- **Regression**: Splits minimize **MSE (variance)**; leaf predicts the **average (mean)** target value of samples in that leaf.
