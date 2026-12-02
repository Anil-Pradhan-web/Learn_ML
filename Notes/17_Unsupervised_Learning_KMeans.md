# 17. Unsupervised Learning & $K$-Means Clustering

> **Prerequisites**: [01_NumPy.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/01_NumPy.md), [12_Distance_Based_ML_Algorithms.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/12_Distance_Based_ML_Algorithms.md) & [13_Feature_Scaling.md](file:///c:/Users/ANIL/Desktop/Learn_ML/Notes/13_Feature_Scaling.md)  
> **Why This Matters in ML**: Every model from Chapter `05` to `16` needed human-labeled targets (`y`). In the real world, 80–90% of company data has **NO labels**! **Unsupervised Learning** discovers hidden groups (**Clustering**) and hidden structure directly from raw features `X` alone.

---

## 1. Supervised vs Unsupervised Learning

| Feature | Supervised Learning | Unsupervised Learning |
|---|---|---|
| **Training Data** | Input `X` **+ Ground-Truth Labels `y`** | **ONLY Input `X`** (Zero labels!) |
| **Goal** | Predict `y` accurately on unseen inputs | Discover hidden groupings, patterns, or compressed structure |
| **Evaluation** | Easy! Compare $\hat{y}$ vs true $y$ (RMSE, F1) | Harder! Measure cluster tightness (WCSS / **Silhouette Score**) |
| **Algorithms** | Linear/Logistic Reg, KNN, Decision Trees, Random Forest | **$K$-Means Clustering**, Hierarchical Clustering, **PCA** |

### Main Types of Unsupervised Tasks
1. **Clustering**: Group similar items together (*Customer Segmentation: Budget vs Premium vs Bargain Hunters*).
2. **Dimensionality Reduction (e.g., PCA)**: Compress 100 correlated columns into 5 clean summary components for speed & visualization.
3. **Anomaly Detection**: Spot unusual fraud transactions or defective factory sensors far away from normal clusters.

> **Hinglish Intuition**:  
> Maan lo tumhe ek tokri me **1,000 bina naam wale fruits** diye jayein. Tum unhe dekh ke **3 alag-alag dher (clusters)** bana dete ho — ek laal-gol wala group, ek peela-lamba wala group, ek chhota-hara wala group! Tumhe nahi pata inke naam *"Apple, Banana, Grapes"* hain — par tumne **similarity ke basis par grouping** kar di! Yahi **Clustering** hai!

---

## 2. How $K$-Means Clustering Works (Step-by-Step)

**$K$-Means** partitions $N$ unlabeled data points into **$K$ non-overlapping groups**, each centered around a **Centroid** ($\boldsymbol{\mu}_k$, the average point of that cluster).

### The 5-Step Algorithm
1. **Choose $K$**: Decide how many clusters you want (e.g., $K = 3$).
2. **Initialize Centroids**: Place $K$ initial cluster centers ($\boldsymbol{\mu}_1, \dots, \boldsymbol{\mu}_K$) using **`k-means++`** (smart spread-out placement so random bad starts don't happen!).
3. **Assignment Step**: Assign every point $\mathbf{x}_i$ to its **closest centroid** using Euclidean distance.
4. **Update Step**: Recalculate each centroid as the **mathematical mean** of all points currently assigned to its cluster:
   $$\boldsymbol{\mu}_k = \frac{1}{|C_k|} \sum_{\mathbf{x}_i \in C_k} \mathbf{x}_i$$
5. **Repeat Until Convergence**: Repeat Steps 3 & 4 until centroids stop moving (or points stop changing clusters)!

---

## 3. Mathematical Objective (WCSS / Inertia) + Solved Numerical

$K$-Means tries to make every cluster as **tight and compact** as possible by minimizing **WCSS (Within-Cluster Sum of Squares)** — called **`inertia_`** in Scikit-Learn:

$$\text{WCSS} = \sum_{k=1}^{K} \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2$$

### Step-by-Step Solved Exam Numerical
Given 4 points: $P_1=(1, 1)$, $P_2=(2, 1)$, $P_3=(8, 8)$, $P_4=(9, 9)$, with $K = 2$ and initial centroids $C_1=(1, 1)$, $C_2=(8, 8)$:

1. **Assignment Step (Closest Centroid)**:
   - $P_1=(1, 1)$ & $P_2=(2, 1)$ are obviously much closer to $C_1=(1, 1)$ $\implies \text{Cluster 1} = \{P_1, P_2\}$.
   - $P_3=(8, 8)$ & $P_4=(9, 9)$ are closer to $C_2=(8, 8)$ $\implies \text{Cluster 2} = \{P_3, P_4\}$.

2. **Update Step (New Centroids = Cluster Means)**:
   - New $C_1 = \left(\frac{1 + 2}{2}, \; \frac{1 + 1}{2}\right) = \mathbf{(1.5, \; 1.0)}$
   - New $C_2 = \left(\frac{8 + 9}{2}, \; \frac{8 + 9}{2}\right) = \mathbf{(8.5, \; 8.5)}$

3. **Compute Total WCSS (Inertia)**:
   - Cluster 1 squared distances from $(1.5, 1.0)$:
     - $P_1$: $(1-1.5)^2 + (1-1)^2 = 0.25$
     - $P_2$: $(2-1.5)^2 + (1-1)^2 = 0.25$
   - Cluster 2 squared distances from $(8.5, 8.5)$:
     - $P_3$: $(8-8.5)^2 + (8-8.5)^2 = 0.25 + 0.25 = 0.50$
     - $P_4$: $(9-8.5)^2 + (9-8.5)^2 = 0.25 + 0.25 = 0.50$
   - **Total WCSS** = $0.25 + 0.25 + 0.50 + 0.50 = \mathbf{1.50}$!

*(In the next iteration, cluster assignments don't change $\implies$ Algorithm has **converged**!)*

---

## 4. Choosing Optimal $K$: The Elbow Method

Since there are no true labels, how do you know whether $K = 2, 3, \text{ or } 5$ is right?
- Notice that as **$K$ increases**, WCSS *always* drops (at $K = N$, every point is its own centroid so WCSS = `0`!).
- So we run $K$-Means for $K = 1, 2, 3, \dots, 10$, plot **$K$ vs WCSS**, and find the **"Elbow"** — the sharp bend where WCSS stops dropping rapidly!

```text
  WCSS (Inertia)
   400 ┼ *  (K=1)
       │  \
       │   \
   123 ┼    *  (K=2)
       │     \
     8 ┼      *──────*──────*   <── ELBOW AT K = 3! (Extra clusters barely help)
       └──────┬──────┬──────┬──▶ Number of Clusters (K)
              3      4      5
```

> **Hinglish Intuition**:  
> $K=1 \to 2 \to 3$ jaate waqt error (`WCSS`) achanak **400 se 123 se seedha 8** par gir gaya (huge gain!). Par $K=3 \to 4 \to 5$ pe error sirf `7.86 -> 6.92 -> 5.98` gira (naam-matr improvement). Jahan graph apni **kohni (Elbow)** ki tarah mudta hai, wahi **$K = 3$ optimal clusters** hai!

---

## 5. Mandatory Feature Scaling & Limitations of $K$-Means

1. **Feature Scaling is MANDATORY!**  
   $K$-Means relies directly on **Euclidean distance**. Always run `StandardScaler()` before `KMeans()`, otherwise `Salary` (`50,000`) will completely erase `Age` (`25`).
2. **Assumes Spherical, Equal-Sized Clusters**: Struggles with crescent moons, rings, or stretched oval shapes (unlike **DBSCAN**).
3. **Sensitive to Outliers**: Since centroids are **Means**, a single far-away outlier pulls the cluster center toward itself!
4. **Must Specify $K$ Manually**: Unlike DBSCAN, you must choose $K$ upfront (using Elbow Method or **Silhouette Score**).

---

## 6. Verified `scikit-learn` Demo ($K$-Means + Elbow Method)

```python
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 200 unlabeled points naturally grouped around 3 centers
X, _ = make_blobs(n_samples=200, centers=3, cluster_std=0.8, random_state=42)

# Always scale features before K-Means!
X_scaled = StandardScaler().fit_transform(X)

# Elbow Method loop (check Inertia for K = 1 to 5)
for k in range(1, 6):
    km = KMeans(n_clusters=k, init="k-means++", n_init="auto", random_state=42)
    km.fit(X_scaled)
    print(f"K={k} -> WCSS (Inertia): {km.inertia_:.2f}")

# Fit final model with optimal K=3
final_km = KMeans(n_clusters=3, random_state=42).fit(X_scaled)
cluster_labels = final_km.labels_    # Assigned cluster ID (0, 1, or 2) per point

# Verified Output:
# K=1 -> WCSS (Inertia): 400.00
# K=2 -> WCSS (Inertia): 122.95
# K=3 -> WCSS (Inertia):   7.86   <-- Sharp Elbow at K=3!
# K=4 -> WCSS (Inertia):   6.92
# K=5 -> WCSS (Inertia):   5.98
```

---

## 7. Exam, Lab & Viva Rapid-Fire Q&A

**Q1. Differentiate between Supervised Learning and Unsupervised Learning.**  
- **Supervised Learning** trains on labeled pairs `(X, y)` to predict targets (Regression/Classification). **Unsupervised Learning** takes only unlabeled features `X` to discover hidden patterns or groupings (Clustering / Dimensionality Reduction).

**Q2. Explain the two repeating steps of the $K$-Means algorithm.**  
1. **Assignment Step**: Assign each point to its nearest centroid using Euclidean distance.  
2. **Update Step**: Recompute each centroid as the mean of all points currently assigned to its cluster. Repeat until convergence.

**Q3. What is Inertia (WCSS), and how does the Elbow Method pick optimal $K$?**  
- **WCSS** measures total squared distance of points from their assigned centroids (tighter clusters = smaller WCSS). Plotting WCSS vs $K$, the **Elbow Method** chooses the $K$ at the sharp bend where additional clusters stop giving substantial reductions in WCSS.

**Q4. Why do we use `init="k-means++"` instead of purely random initialization?**  
- Random initialization can place two initial centroids right next to each other, trapping $K$-Means in poor local clusters. `k-means++` spaces initial centroids smartly far apart for faster, reliable convergence.

**Q5. Difference between KNN (`12`) and $K$-Means (`17`)? (Classic Viva Trap!)**  
- **KNN (K-Nearest Neighbors)** is a **Supervised** algorithm needing labels `y` for classification/regression (`K` = neighbors voted on).  
- **$K$-Means** is an **Unsupervised** clustering algorithm needing NO labels (`K` = number of cluster groups to discover).
