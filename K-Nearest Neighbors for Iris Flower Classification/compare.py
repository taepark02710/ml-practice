import csv
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import implementation

# -----------------------------
# Settings
# -----------------------------
k = 3
train_path = "K-Nearest Neighbors for Iris Flower Classification/train_set.csv"
test_path = "K-Nearest Neighbors for Iris Flower Classification/test_set.csv"

# -----------------------------
# Load training data
# -----------------------------
X_train = []
y_train = []

with open(train_path) as csv_file:
    csv_reader = csv.reader(csv_file)
    next(csv_reader)

    for record in csv_reader:
        X_train.append([
            float(record[1]),
            float(record[2]),
            float(record[3]),
            float(record[4])
        ])
        y_train.append(record[5])

X_train = np.array(X_train)

# -----------------------------
# Load test data
# -----------------------------
X_test = []
y_test = []

with open(test_path) as csv_file:
    csv_reader = csv.reader(csv_file)
    next(csv_reader)

    for record in csv_reader:
        X_test.append([
            float(record[1]),
            float(record[2]),
            float(record[3]),
            float(record[4])
        ])
        y_test.append(record[5])

X_test = np.array(X_test)

# -----------------------------
# Create classifiers
# -----------------------------
my_knn = implementation.KNN(k=k, train_data=train_path)

sk_knn = KNeighborsClassifier(n_neighbors=k)
sk_knn.fit(X_train, y_train)

# -----------------------------
# Compare every test sample
# -----------------------------
distance_errors = 0
neighbor_errors = 0
prediction_errors = 0

for sample_num, target in enumerate(X_test):

    # ----- Distance comparison -----
    my_distances = np.array(my_knn.distance(target))
    sk_distances = np.linalg.norm(X_train - target, axis=1)

    difference = np.abs(my_distances - sk_distances)

    if np.max(difference) > 1e-12:
        distance_errors += 1
        print(f"\nDistance mismatch on sample {sample_num}")
        print("Max difference:", np.max(difference))

    # ----- Neighbor comparison -----
    my_neighbors = np.argsort(my_distances)[:k]
    sk_neighbors = np.argsort(sk_distances)[:k]

    if not np.array_equal(my_neighbors, sk_neighbors):
        neighbor_errors += 1
        print(f"\nNeighbor mismatch on sample {sample_num}")
        print("Mine     :", my_neighbors)
        print("Sklearn  :", sk_neighbors)

    # ----- Prediction comparison -----
    my_prediction = my_knn.classify(target)
    sk_prediction = sk_knn.predict(target.reshape(1, -1))[0]

    if my_prediction != sk_prediction:
        prediction_errors += 1
        print(f"\nPrediction mismatch on sample {sample_num}")
        print("Target    :", target)
        print("Actual    :", y_test[sample_num])
        print("Mine      :", my_prediction)
        print("Sklearn   :", sk_prediction)

# -----------------------------
# Summary
# -----------------------------
print("\n==============================")
print("Comparison Complete")
print("==============================")
print(f"Distance mismatches : {distance_errors}")
print(f"Neighbor mismatches : {neighbor_errors}")
print(f"Prediction mismatches : {prediction_errors}")

if distance_errors == 0 and neighbor_errors == 0 and prediction_errors == 0:
    print("\n✅ Your implementation matches scikit-learn for every test sample.")