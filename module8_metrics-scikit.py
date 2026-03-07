import numpy as np
from sklearn.metrics import precision_score, recall_score


def read_positive_integer(prompt: str) -> int:
    while True:
        try:
            value = int(input(prompt))
            if value <= 0:
                print("Please enter a positive integer.")
                continue
            return value
        except ValueError:
            print("Invalid input. Please enter a positive integer.")


def read_binary_value(prompt: str) -> int:
    while True:
        try:
            value = int(input(prompt))
            if value not in (0, 1):
                print("Please enter only 0 or 1.")
                continue
            return value
        except ValueError:
            print("Invalid input. Please enter 0 or 1.")


def main() -> None:
    n = read_positive_integer("Enter N (positive integer): ")

    # Numpy-based data initialization
    data = np.zeros((n, 2), dtype=int)

    # Numpy-based data insertion
    for i in range(n):
        print(f"\nPoint {i + 1}:")
        x = read_binary_value("Enter x (ground truth, 0 or 1): ")
        y = read_binary_value("Enter y (predicted, 0 or 1): ")
        data[i, 0] = x
        data[i, 1] = y

    # Split into ground truth and predictions
    y_true = data[:, 0]
    y_pred = data[:, 1]

    # Scikit-learn metrics
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)

    print("\nResults:")
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")


if __name__ == "__main__":
    main()