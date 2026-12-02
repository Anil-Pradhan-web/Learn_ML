# 01. NumPy for Machine Learning

> **Prerequisites**: Basic Python (variables, lists, loops, functions)  
> **Why This Comes First**: Almost every Python ML library — **Pandas, Matplotlib, Scikit-Learn, PyTorch, TensorFlow** — is built on top of NumPy arrays. If you understand NumPy shapes, axes, and matrix math, 50% of beginner ML bugs disappear automatically.

---

## 1. Problem & Motivation: Why Do We Need NumPy?

### The Problem with Normal Python Lists
Suppose you have a dataset of 1,000,000 house prices and want to apply a 10% increase or multiply features by weights.

1. **No Element-Wise Math**: `[1, 2, 3] * 2` gives `[1, 2, 3, 1, 2, 3]`, NOT `[2, 4, 6]`. You have to write `for` loops everywhere.
2. **Slow Execution**: Python lists store *pointers* to scattered objects in memory and check data types on every single element during a loop.
3. **Weak Multi-Dimensional Math**: Doing matrix multiplication ($X \cdot w$) or finding determinants with nested Python lists (`[[1, 2], [3, 4]]`) is messy and painfully slow.

### How NumPy Solves This
**NumPy (Numerical Python)** introduces the **`ndarray`** (N-dimensional array):
- Stores elements of the **same data type** in **contiguous (continuous) memory blocks**.
- Runs heavy mathematical operations in compiled **C code** behind the scenes (10x–100x faster than Python loops).
- Supports clean **vectorized** and **linear algebra** operations out of the box.

> **Hinglish Intuition**:  
> Python `list` ek aisi train hai jisme har dabbe me alag-alag cheez rakhi hai (number, string, object) aur wo alag-alag tracks pe bikhre hue hain — check karne me time lagta hai.  
> NumPy `ndarray` ek **bullet train** hai jisme har dabba strictly same size aur same type (sirf numbers) ka hai aur sab ek line me chipke hue hain — CPU ek baar me poori line process kar deta hai!

---

## 2. Core Concept: `ndarray`, Dimensions & Key Attributes

### Simple English Definition
An **`ndarray`** is a fixed-size, homogeneous (same data type) multi-dimensional grid of values indexed by non-negative integers.

### Dimension Hierarchy in ML
| Dimension (`ndim`) | Math Name | ML Example | Shape Example |
|---|---|---|---|
| **0D** | Scalar | A single loss value or bias $b$ | `()` |
| **1D** | Vector | Target labels $y$ for 5 students | `(5,)` |
| **2D** | Matrix | Feature table $X$: 100 rows (samples) $\times$ 4 columns (features) | `(100, 4)` |
| **3D** | 3D Tensor | 10 color images of size $28 \times 28 \times 3$ | `(10, 28, 28, 3)` (4D) |

### Essential Inspection Attributes
```python
import numpy as np

X = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print("Shape :", X.shape)  # (2, 3) -> 2 rows, 3 columns
print("Dim   :", X.ndim)   # 2 -> 2D matrix
print("Size  :", X.size)   # 6 -> total elements (2 * 3)
print("Dtype :", X.dtype)  # int64 / int32 -> data type of elements
```

> **Hinglish Tip**:  
> Jab bhi ML code me error aaye, sabse pehle `print(X.shape)` likhna. 80% Scikit-Learn errors galat `.shape` ki wajah se hote hain!

---

## 3. Array Creation & Reproducible Random Numbers

### Common Ways to Create Arrays
```python
# 1. From Python list
a = np.array([1, 2, 3], dtype=float)

# 2. Placeholder arrays (often used to initialize weights or empty tables)
zeros = np.zeros((3, 2))        # 3x2 matrix of 0.0
ones  = np.ones((2, 4))         # 2x4 matrix of 1.0
eye   = np.eye(3)               # 3x3 Identity matrix (diagonal = 1)

# 3. Sequences (great for plotting smooth regression lines!)
seq1 = np.arange(0, 10, 2)      # [0, 2, 4, 6, 8] -> step size = 2 (stop excluded)
seq2 = np.linspace(0, 10, 5)    # [0., 2.5, 5., 7.5, 10.] -> 5 evenly spaced points (stop included)
```

### Random Number Generation & `np.random.seed()` (Important for Exams!)
In ML, we frequently generate synthetic noise, initialize neural network weights, or shuffle data randomly.

```python
np.random.seed(42)  # Locks the random number sequence

uniform_nums = np.random.uniform(1, 10, size=5)  # Equal chance between 1 and 10
normal_nums  = np.random.normal(loc=0, scale=1, size=5)  # Bell curve (mean=0, std=1)
rand_ints    = np.random.randint(10, 50, size=(2, 3))    # Random integers in 2x3 grid
```

- **Why set `np.random.seed(42)`?**  
  Without a seed, every run produces different numbers. Setting a seed ensures **reproducibility** — you, your teammate, and your teacher get the exact same output every time the script runs.

---

## 4. Indexing, Slicing & Boolean Filtering

### 1D and 2D Indexing (`arr[row, col]`)
```python
M = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print(M[0, 2])      # 30   -> Row 0, Col 2
print(M[:, 1])      # [20, 50, 80] -> All rows, Column 1 (single feature column!)
print(M[0:2, 1:3])  # [[20, 30], [50, 60]] -> First 2 rows, cols 1 & 2
```

### Boolean Masking & `np.where()` (Condition Filtering)
```python
scores = np.array([55, 82, 74, 91, 68])

# 1. Boolean mask: returns elements meeting a condition
passed = scores[scores >= 75]          # [82, 91]

# 2. Indices meeting condition
pass_idx = np.where(scores >= 75)[0]   # [1, 3]

# 3. Ternary if-else across entire array (Zero loops!)
labels = np.where(scores >= 75, "Pass", "Fail")
# ['Fail', 'Pass', 'Fail', 'Pass', 'Fail']
```

> **Careful with Views vs Copies**:  
> Slicing (`sub = M[:2, :2]`) creates a **view** (shares memory with `M`). Modifying `sub` changes `M` too! Use `M[:2, :2].copy()` if you want an independent copy.

---

## 5. The `axis=0` vs `axis=1` Rule (Exam Favorite!)

Students lose easy 2-mark questions just by swapping `axis=0` and `axis=1`. Let's lock this permanently.

### Visual Rule
Think of a 2D array `(rows, columns)`:
- **Index `0` of shape** = Rows (vertical direction $\downarrow$) $\implies$ `axis=0` collapses **down the rows** to give **one result per column** (**Column-wise**).
- **Index `1` of shape** = Columns (horizontal direction $\rightarrow$) $\implies$ `axis=1` collapses **across the columns** to give **one result per row** (**Row-wise**).

```text
           axis=0 (collapse vertically ↓)
         ┌───────┬───────┬───────┐
         │  10   │  -20  │  30   │  ──▶ axis=1 (collapse horizontally →) = Row 0 result
         ├───────┼───────┼───────┤
         │  40   │  -50  │  60   │  ──▶ axis=1 = Row 1 result
         ├───────┼───────┼───────┤
         │  70   │   80  │ -90   │  ──▶ axis=1 = Row 2 result
         └───────┴───────┴───────┘
             ↓       ↓       ↓
           Col 0   Col 1   Col 2   (axis=0 results)
```

> **Hinglish Memory Trick**:  
> **"Axis jis direction me chalti hai, wo direction khatam (collapse) ho jati hai!"**  
> - `axis=0` = vertical (rows ke along chalna) $\rightarrow$ rows collapse ho gayi $\rightarrow$ **Column-wise answer** milta hai.  
> - `axis=1` = horizontal (columns ke along chalna) $\rightarrow$ columns collapse ho gaye $\rightarrow$ **Row-wise answer** milta hai.

### Solved Dry-Run Example
```python
data = np.array([
    [10, -20,  30],
    [40, -50,  60],
    [70,  80, -90]
])

print("Row means    (axis=1):", np.mean(data, axis=1))  # [ 6.67, 16.67, 20.0 ]
print("Column means (axis=0):", np.mean(data, axis=0))  # [40.0,   3.33,  0.0 ]
print("Column max   (axis=0):", np.max(data, axis=0))   # [70, 80, 60]
print("Row min      (axis=1):", np.min(data, axis=1))   # [-20, -50, -90]
print("Row std      (axis=1):", np.std(data, axis=1))   # [20.55, 47.84, 77.89]
```

### `argmax` and `argmin` (Index of Winner)
`np.max()` gives the *value*; `np.argmax()` gives the *position (index)* of that maximum value. Very common in classification (picking the class with highest probability!).
```python
probs = np.array([0.10, 0.72, 0.18])  # Predicted class probabilities
predicted_class = np.argmax(probs)     # 1 (index of 0.72)
```

---

## 6. Vectorization & Broadcasting (Hard Topic Simplified)

### Vectorization (No `for` Loops)
Vectorization means applying an operation to the **entire array at once**:
```python
x = np.array([1, 2, 3, 4])
y = 2 * x + 5   # [7, 9, 11, 13] -> happens element-by-element in C
```

### Broadcasting (Operations on Different Shapes)
**Simple English**: Broadcasting is how NumPy automatically stretches smaller arrays across larger arrays during arithmetic operations so they have compatible shapes — without copying data in memory.

> **Hinglish Intuition**:  
> Maan lo ek `(3, 2)` matrix hai (3 students, 2 subjects ke marks) aur tumhare paas ek `(2,)` array hai `[5, 10]` (Subject 1 me +5 grace marks, Subject 2 me +10 grace marks).  
> Tumhe 3 baar `[5, 10]` manually duplicate karne ki zaroorat nahi — NumPy `[5, 10]` ko **automatically neeche 3 rows tak stretch (broadcast)** karke add kar deta hai!

### The 2 Golden Rules of Broadcasting (Check Right $\rightarrow$ Left!)
Compare shapes from the **trailing (rightmost)** dimension backwards. Two dimensions are compatible if:
1. They are **equal**, OR
2. One of them is **`1`** (or missing, which NumPy pads with `1` on the left).

#### Dry-Run Check:
| Array A Shape | Array B Shape | Step-by-Step Comparison (Right to Left) | Result Shape | Valid? |
|---|---|---|---|---|
| `(3, 2)` | `(2,)` $\rightarrow$ `(1, 2)` | Cols: `2 == 2` (OK), Rows: `3` vs `1` (stretch `1` $\rightarrow$ `3`) | `(3, 2)` | Yes |
| `(4, 1)` | `(1, 3)` | Cols: `1` vs `3` ($\rightarrow 3$), Rows: `4` vs `1` ($\rightarrow 4$) | `(4, 3)` | Yes |
| `(3, 2)` | `(3,)` $\rightarrow$ `(1, 3)` | Cols: `2` vs `3` (**Neither equal nor 1!**) | — | **ValueError!** |

```python
marks = np.array([[70, 60],
                  [80, 75],
                  [90, 85]])       # Shape (3, 2)
bonus = np.array([5, 10])          # Shape (2,) -> treated as (1, 2)

updated_marks = marks + bonus
# [[75, 70],
#  [85, 85],
#  [95, 95]]
```

---

## 7. Reshaping & The Famous Scikit-Learn `(N,)` vs `(N, 1)` Trap

### Why `.reshape()` Matters in ML
In Scikit-Learn, every model expects:
- Feature Matrix **`X`** to be **2D**: `(n_samples, n_features)`
- Target Vector **`y`** to be **1D**: `(n_samples,)`

If you have only **1 feature** (like `Area_sqft` for 100 houses), a 1D NumPy array has shape `(100,)`. Passing it directly to `model.fit(X, y)` crashes!

```python
area = np.array([800, 1200, 1500, 2000])
print(area.shape)  # (4,) -> 1D array! Scikit-learn REJECTS this for X!

# Fix: Convert 1D (4,) to 2D column vector (4, 1)
X = area.reshape(-1, 1)
print(X.shape)     # (4, 1) -> 4 rows, 1 column! Scikit-learn ACCEPTS this!
```

> **Hinglish Meaning of `-1` in `reshape(-1, 1)`**:  
> `-1` ka matlab hota hai *"NumPy bhai, columns `1` fix rakho, rows kitni chahiye wo tum khud total elements dekh ke calculate kar lo!"*  
> Example: Agar array me 100 elements hain aur tum `reshape(-1, 1)` likhte ho, toh NumPy automatically `100 / 1 = 100` rows bana dega $\rightarrow$ `(100, 1)`.  
> Aur wapas 2D ko 1D banana ho toh `X.ravel()` ya `X.flatten()` use hota hai.

---

## 8. Linear Algebra Essentials for ML

Machine Learning models are built on matrix equations. For example, Multiple Linear Regression prediction is simply:
$$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$$

| Operation | Math Formula | NumPy Syntax | ML Use Case |
|---|---|---|---|
| **Element-wise Multiply** | $A_{ij} \times B_{ij}$ | `A * B` | Scaling features / Hadamard product |
| **Matrix Multiplication** | $C = A \cdot B$ | `A @ B` or `np.dot(A, B)` | Computing predictions $\mathbf{X}\mathbf{w}$, Neural Net layers |
| **Transpose** | $A^T$ | `A.T` | Normal Equation $(\mathbf{X}^T \mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ |
| **Determinant** | $\det(A)$ | `np.linalg.det(A)` | Checking if matrix is invertible ($\det(A) \neq 0$) |
| **Inverse** | $A^{-1}$ | `np.linalg.inv(A)` | Closed-form OLS solution for weights |

### Code Example (Matrix Multiplication Rule: `(m, n) @ (n, p) -> (m, p)`)
```python
A = np.array([[2, -4],
              [-6, 8]])    # Shape (2, 2)
B = np.array([[1, -3],
              [-5, -7]])   # Shape (2, 2)

print("Element-wise A * B:\n", A * B)       # Multiplies matching positions
print("Matrix Dot A @ B:\n", A @ B)         # Row of A dot Column of B
print("Transpose A.T:\n", A.T)
print("Determinant:", np.linalg.det(A))     # 2*8 - (-4)*(-6) = 16 - 24 = -8.0
print("Inverse A^-1:\n", np.linalg.inv(A))
```

> **Exam Warning**: Never confuse `A * B` (element-wise) with `A @ B` (matrix multiplication)! For `A @ B` to work, inner dimensions must match: `(samples, features) @ (features, 1) -> (samples, 1)`.

---

## 9. Exam, Lab & Viva Rapid-Fire Q&A

**Q1. What is the difference between `shape = (5,)` and `shape = (5, 1)`?**  
- `(5,)` is a **1D vector** (1 axis, 5 elements).  
- `(5, 1)` is a **2D matrix** (2 axes: 5 rows, 1 column). Scikit-Learn requires 2D `(n_samples, n_features)` for input `X`, so `(5,)` throws a `ValueError` unless reshaped to `(5, 1)`.

**Q2. Why do we get `ValueError: Expected 2D array, got 1D array instead` in Scikit-Learn?**  
- Because a single feature was passed as a 1D array or Pandas Series of shape `(N,)`. Fix it using `X.reshape(-1, 1)` (for NumPy) or `df[["col"]]` (for Pandas).

**Q3. In a `(4, 3)` marks matrix (4 students, 3 subjects), how do you find each student's average vs each subject's average?**  
- Each student is a **row**, so student average = `np.mean(marks, axis=1)` (shape `(4,)`).  
- Each subject is a **column**, so subject average = `np.mean(marks, axis=0)` (shape `(3,)`).

**Q4. Difference between `np.arange(0, 10, 2)` and `np.linspace(0, 10, 5)`?**  
- `arange` takes **step size** (`2`) and *excludes* the stop value (`[0, 2, 4, 6, 8]`).  
- `linspace` takes **number of points** (`5`) and *includes* the stop value (`[0., 2.5, 5., 7.5, 10.]`).

**Q5. What is the difference between `np.max(arr)` and `np.argmax(arr)`?**  
- `np.max()` returns the **largest value** itself; `np.argmax()` returns the **index** where that largest value occurs.
