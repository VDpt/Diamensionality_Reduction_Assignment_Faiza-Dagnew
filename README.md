# DIMENSIONALITY REDUCTION ASSIGNMENT

**Name:** Faiza Dagnew Ali  
**ID:** 0776/16  
**Course:** Machine Learning  
**Assignment Title:** Dimensionality Reduction

**Original demonstration theme:** Ethiopian coffee quality analysis  
**Purpose:** Explain dimensionality reduction, feature selection, and six feature-extraction algorithms, with Python demonstrations.

> The coffee dataset in this assignment is a reproducible synthetic teaching dataset. It is not a real-world coffee laboratory dataset. The theme and demonstration are selected to make the assignment distinct; the underlying algorithms are standard methods from the cited literature.

## 1. What is dimensionality reduction?

Dimensionality reduction is the process of representing data with fewer variables (features) while retaining as much useful information as possible. It can make data easier to visualize, reduce storage and computation, remove irrelevant or redundant information, and sometimes improve a model's generalization.

There are two broad approaches:

- **Feature selection:** keep a subset of the original features.
- **Feature extraction:** create new, lower-dimensional features by transforming or learning from the original features.

Dimensionality reduction can be used before supervised learning or for unsupervised exploration. The particular algorithm determines whether class labels are required.

## 2. How dimensionality reduction works

A typical workflow is:

1. Collect a dataset and identify its features.
2. Clean missing values and handle categorical variables where necessary.
3. Scale numerical features when the selected algorithm is scale-sensitive.
4. Select important original features or transform the original features into fewer new dimensions.
5. Train or visualize using the reduced representation.
6. Evaluate whether useful information was retained.

For example, a coffee dataset might contain moisture, bean size, density, altitude, rainfall, fermentation duration, drying duration, defect rate, aroma, acidity, and body. A two-dimensional representation can help visualize patterns that are difficult to inspect across all original columns.

## 3. Feature selection techniques

Feature selection chooses existing columns; it does not create new features. It can improve interpretability and reduce unnecessary input variables.

### 3.1 Filter methods

**Meaning:** Features are ranked using a statistical score before a machine-learning model is trained.

**How it works:** A scoring method measures the relationship between each feature and the target. The highest-scoring features are retained.

**Example:** In the coffee illustration, an ANOVA F-test can rank features according to how strongly their values differ across the Standard, Premium, and Specialty classes. `SelectKBest` keeps the five highest-ranked features.

**Advantages:** Fast, simple, and independent of a particular predictive model.  
**Limitations:** A feature is often evaluated individually, so interactions between features may be missed.

### 3.2 Wrapper methods

**Meaning:** A wrapper method evaluates groups or subsets of features by repeatedly training a chosen model.

**How it works:** A search procedure adds or removes features and compares model performance. Recursive Feature Elimination (RFE) repeatedly removes the least useful features according to the estimator.

**Example:** RFE with logistic regression selects five coffee characteristics that are useful to the classification model.

**Advantages:** Considers how features work together for a particular estimator.  
**Limitations:** Can be computationally expensive and may depend on the chosen model.

### 3.3 Embedded methods

**Meaning:** Feature selection happens as part of model training.

**How it works:** The learning algorithm applies a built-in selection mechanism. For example, L1 regularization can shrink some model coefficients to zero.

**Example:** L1-regularized logistic regression is used to identify a smaller set of coffee characteristics for predicting the quality class.

**Advantages:** Selection is integrated into model fitting and is often more efficient than wrapper searches.  
**Limitations:** Results depend on the model and regularization settings.

## 4. Feature extraction algorithms

Feature extraction transforms the original columns into a smaller set of new variables called components or latent features. The new components may not have the same direct meaning as the original columns.

### A. Principal Component Analysis (PCA)

**What it is:** PCA is an unsupervised linear technique that creates new, uncorrelated components. The first component captures the greatest possible variance; each later component captures as much remaining variance as possible while being orthogonal to earlier components.

**How it works:**

1. Scale features when they use different units.
2. Calculate the covariance structure of the data.
3. Find principal directions (eigenvectors) and their variances (eigenvalues).
4. Rank the directions by explained variance.
5. Project the original observations onto the selected directions.

**When to use it:** Use PCA when many numerical features are correlated and a compact representation is needed. It is also useful for exploratory visualization.

**Coffee example:** Reduce twelve measured or illustrative coffee characteristics to two principal components and inspect the resulting plot. The explained-variance ratios indicate how much variation the two components retain.

**limitation:** PCA does not use class labels. High variance does not necessarily mean high predictive importance.

### B. Linear Discriminant Analysis (LDA)

**What it is:** LDA is a supervised dimensionality-reduction technique that finds linear combinations of features that separate known classes.

**How it works:**

1. Calculate the mean of each class and the overall mean.
2. Measure within-class scatter and between-class scatter.
3. Find directions that increase between-class separation relative to within-class variation.
4. Project observations onto the selected discriminant directions.

**When to use it:** Use LDA when class labels are available and the goal is to obtain a compact representation that separates classes.

**Coffee example:** Use the known Standard, Premium, and Specialty labels to find directions that make the three coffee classes easier to distinguish.

**limitation:** LDA is supervised and its maximum number of components is at most the number of classes minus one. With three classes, at most two discriminant components are available.

### C. t-distributed Stochastic Neighbor Embedding (t-SNE)

**What it is:** t-SNE is a nonlinear technique commonly used to visualize high-dimensional data in two or three dimensions. It aims to preserve local neighbourhood similarities.

**How it works:**

1. Estimate similarities between observations in the original feature space.
2. Represent similarities in a lower-dimensional space.
3. Optimize the low-dimensional positions so that nearby relationships are represented as well as possible.

**When to use it:** Use t-SNE mainly to explore local clusters or neighbourhood patterns in a visualization.

**Coffee example:** Project the coffee records into two dimensions and color the points by their known quality class to inspect local groupings.

**limitation:** Distances between far-apart groups and the sizes of visual clusters should not automatically be interpreted as reliable global measurements. Results can depend on settings such as perplexity and random initialization. t-SNE is generally not a replacement for a predictive model.

### D. Uniform Manifold Approximation and Projection (UMAP)

**What it is:** UMAP is a nonlinear dimensionality-reduction method based on manifold-learning ideas. It aims to preserve local structure and can retain some broader structure in a useful low-dimensional representation.

**How it works:**

1. Find each observation's nearest neighbours.
2. Build a weighted representation of the local neighbourhood graph.
3. Construct a low-dimensional graph.
4. Optimize the low-dimensional representation to make its graph structure resemble the original neighbourhood structure.

**When to use it:** Use UMAP for exploratory visualization and for creating compact representations of complex datasets. It is useful when relationships may be nonlinear.

**Coffee example:** Create a two-dimensional map of coffee records and examine whether nearby records tend to have similar quality labels.

**limitation:** The result depends on parameters such as `n_neighbors` and `min_dist`. A visualization does not prove that natural classes exist.

### E. Autoencoder

**What it is:** An autoencoder is a neural network trained to reproduce its input. Its encoder maps input features into a smaller latent representation, and its decoder attempts to reconstruct the original input from that representation.

**How it works:**

1. Send the input through the encoder.
2. Compress it into a narrow middle layer called the bottleneck.
3. Decode the bottleneck representation to reconstruct the input.
4. Compare the reconstruction with the original input using a loss function.
5. Adjust network weights to reduce reconstruction error.

**When to use it:** Use an autoencoder when relationships are complex or nonlinear and enough data are available to train a neural network.

**Coffee example:** The script trains a small neural network to reconstruct the twelve scaled coffee features through a three-neuron bottleneck. The bottleneck activations are the compressed representation.

**limitation:** An autoencoder does not automatically learn features that separate quality classes. Its quality depends on the architecture, training data, scaling, and training process.

### F. Independent Component Analysis (ICA)

**What it is:** ICA is a statistical technique that separates observed data into components that are as statistically independent as possible, under its assumptions.

**How it works:**

1. Center and usually whiten the input data.
2. Estimate a transformation that makes the resulting components statistically independent.
3. Transform the original observations into independent-component values.

**When to use it:** Use ICA when observations may be mixtures of underlying statistically independent sources, such as signal-processing tasks.

**Coffee example:** Apply ICA to the scaled coffee characteristics to obtain two independent-component coordinates for exploration. This is an educational demonstration; it does not claim that the components are actual physical coffee properties.

**limitation:** ICA relies on assumptions about the sources and their mixtures. Statistical independence is not the same as uncorrelatedness.

## 8. References

1. Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: A review and recent developments. _Philosophical Transactions of the Royal Society A_, 374(2065), 20150202. https://doi.org/10.1098/rsta.2015.0202
2. Hastie, T., Tibshirani, R., & Friedman, J. (2009). _The Elements of Statistical Learning: Data Mining, Inference, and Prediction_ (2nd ed.). Springer.
3. Bishop, C. M. (2006). _Pattern Recognition and Machine Learning_. Springer.
4. Goodfellow, I., Bengio, Y., & Courville, A. (2016). _Deep Learning_. MIT Press.
5. Murphy, K. P. (2022). _Probabilistic Machine Learning: An Introduction_. MIT Press.
