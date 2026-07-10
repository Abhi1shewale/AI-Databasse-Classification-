# ============================================
# Project 2: Data Classification Using AI
# Author: Your Name
# ============================================

# Import required libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    # Step 1: Load Iris Dataset
    iris = load_iris()

    # Features and Target
    X = iris.data
    y = iris.target

    # Step 2: Split Dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Step 3: Create Model
    model = DecisionTreeClassifier(random_state=42)

    # Step 4: Train Model
    model.fit(X_train, y_train)

    # Step 5: Predict
    y_pred = model.predict(X_test)

    # Step 6: Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("=" * 50)
    print("      AI DATA CLASSIFICATION PROJECT")
    print("=" * 50)

    print("\nDataset Loaded Successfully")
    print("Total Samples :", len(X))
    print("Training Data :", len(X_train))
    print("Testing Data  :", len(X_test))

    print("\nModel Trained Successfully!")

    print("\nAccuracy: {:.2f}%".format(accuracy * 100))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    ))

    # Predict New Flower
    new_flower = [[5.1, 3.5, 1.4, 0.2]]
    prediction = model.predict(new_flower)

    print("\nPrediction for New Flower:")
    print("Predicted Class:", iris.target_names[prediction[0]])

except Exception as e:
    print("\nAn Error Occurred!")
    print(e)

# Keep CMD window open
input("\nPress Enter to Exit...")