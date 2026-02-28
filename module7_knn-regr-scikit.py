import sys
import numpy as np
from sklearn.neighbors import KNeighborsRegressor

def read_positive_int(prompt: str) -> int:
   
    try:
        value = int(input(prompt).strip())
    except ValueError:
        raise ValueError("Input must be an integer.")
    if value <= 0:
        raise ValueError("Input must be a positive integer.")
    return value

def read_float(prompt: str) -> float:
    
    try:
        return float(input(prompt).strip())
    except ValueError:
        raise ValueError("Input must be a real number (float).")

def main():
    try:
        
        N = read_positive_int("Enter N (positive integer): ")
        k = read_positive_int("Enter k (positive integer): ")

        X_train = np.empty((N, 1), dtype=float)  # shape (N, 1) for sklearn
        y_train = np.empty((N,), dtype=float)    # shape (N,)

        print("Enter training points one by one (x then y):")
        for i in range(N):
            x_i = read_float(f"Point {i+1} - x: ")
            y_i = read_float(f"Point {i+1} - y: ")
            X_train[i, 0] = x_i
            y_train[i] = y_i

        
        y_variance = float(np.var(y_train, ddof=0))

        X_query = read_float("Enter query X: ")

       
        if k > N:
            print(f"Error: k ({k}) must be <= N ({N}).")
            print(f"Variance of training labels (y): {y_variance}")
            return

       
        model = KNeighborsRegressor(n_neighbors=k, weights="uniform")
        model.fit(X_train, y_train)

        y_pred = float(model.predict(np.array([[X_query]], dtype=float))[0])

        print(f"Predicted Y (k-NN Regression, k={k}) at X={X_query}: {y_pred}")
        print(f"Variance of training labels (y): {y_variance}")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()