
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def evaluate_models(trained_models, X_test, y_test):

    results = []

    for name, model in trained_models.items():

        print("\n" + "#" * 50)
        print(f"Model: {name}")

        pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, pred)
        precision = precision_score(
            y_test, pred, average="weighted", zero_division=0
        )
        recall = recall_score(
            y_test, pred, average="weighted", zero_division=0
        )
        f1 = f1_score(
            y_test, pred, average="weighted", zero_division=0
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        print(classification_report(y_test, pred))

        cf_matrix = confusion_matrix(y_test, pred)

        plt.figure(figsize=(5, 4))

        sns.heatmap(
            cf_matrix,
            annot=True,
            fmt="d",
            cmap="Blues"
        )

        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.show()

    return results
