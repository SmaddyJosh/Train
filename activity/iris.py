import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import euclidean

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)

print('Classes:', iris.target_names)
print('Dataset shape:', X.shape)
print(X.head())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

accuracies = []
k_range = range(1, 21)
for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    accuracies.append(accuracy_score(y_test, knn.predict(X_test)))

plt.figure(figsize=(8, 4))
plt.plot(k_range, accuracies, marker='o', color='steelblue')
plt.xlabel('Value of K')
plt.ylabel('Accuracy')
plt.title('K vs Accuracy — Finding Best K')
plt.grid(True)
plt.show()

best_k = k_range[accuracies.index(max(accuracies))]
print(f'Best K = {best_k}, Accuracy = {max(accuracies):.4f}')

knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)
print('Accuracy:', accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=iris.target_names))

p1 = X_scaled[0]
p2 = X_scaled[1]
dist = euclidean(p1, p2)
print(f'Euclidean distance between sample 0 and 1: {dist:.4f}')

new_flower = scaler.transform([[5.1, 3.5, 1.4, 0.2]])
pred = knn.predict(new_flower)[0]
print('Predicted species:', iris.target_names[pred])
