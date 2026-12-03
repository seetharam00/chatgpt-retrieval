# Machine Learning Study Notes

## Types of machine learning
- **Supervised learning**: learn from labeled examples (input -> known output). Examples: regression, classification.
- **Unsupervised learning**: find structure in unlabeled data. Examples: clustering (k-means), dimensionality reduction (PCA).
- **Reinforcement learning**: an agent learns by trial and error from rewards.

## Common algorithms
- **Linear regression** predicts a number by fitting a straight line that minimizes the squared error.
- **Logistic regression** predicts the probability of a class using the sigmoid function; despite its name it is a classifier.
- **Decision trees** split the data with yes/no questions; **random forests** average many trees to reduce overfitting.
- **k-Nearest Neighbors (kNN)** classifies a point by the majority label of its k closest points.
- **k-means** groups data into k clusters by repeatedly assigning points to the nearest center and moving the centers.

## Support Vector Machines (SVM)
- An SVM finds the hyperplane that separates two classes with the **largest margin**.
- The data points closest to the hyperplane are called **support vectors**; they alone define the boundary.
- The **C parameter** controls the trade-off: a large C tries to classify every training point correctly (narrow margin, risk of overfitting); a small C allows some mistakes for a wider margin.
- The **kernel trick** lets an SVM draw non-linear boundaries by implicitly mapping data to a higher-dimensional space. Common kernels: linear, polynomial, and RBF (radial basis function).
- For the RBF kernel, **gamma** controls how far the influence of one training point reaches; a high gamma gives a very wiggly boundary.
- In scikit-learn: `from sklearn.svm import SVC`, then `SVC(kernel="rbf", C=1.0, gamma="scale")`.

## Evaluating models
- Split data into training and test sets, e.g. `train_test_split(X, y, test_size=0.2)`.
- **Accuracy** = correct predictions / all predictions. Misleading when classes are imbalanced.
- **Precision** = TP / (TP + FP): of the items predicted positive, how many were right.
- **Recall** = TP / (TP + FN): of the real positives, how many were found.
- **F1 score** is the harmonic mean of precision and recall.
- **Overfitting**: great on training data, poor on new data. Fix with more data, regularization, simpler models or cross-validation.
- **Cross-validation** (e.g. 5-fold) trains and tests on 5 different splits and averages the scores.
