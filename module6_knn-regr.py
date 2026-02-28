import numpy as np

def read_positive_int(prompt: str) -> int:
   
    while True:
        try:
            val = int(input(prompt).strip())
            if val <= 0:
                print("Error: please enter a positive integer.")
                continue
            return val
        except ValueError:
            print("Error: please enter a valid integer.")
def read_float(prompt: str) -> float:
    
    while True:
        try:
            return float(input(prompt).strip())
        except ValueError:
            print("Error: please enter a valid real number.")

def knn_regression_1d(xs: np.ndarray, ys: np.ndarray, x_query: float, k: int) -> float:
    
    # Distances: |x - x_query|
    dists = np.abs(xs - x_query)

    # Indices of k smallest distances (unordered but correct set)
    knn_idx = np.argpartition(dists, k - 1)[:k]

    # Prediction: average of their y-values
    return float(np.mean(ys[knn_idx]))

def main():
    # 1) Read N
    N = read_positive_int("Enter N (number of training points, positive integer): ")

    # 2) Read k
    k = read_positive_int("Enter k (number of neighbors, positive integer): ")

    # Validate k early (as required)
    if k > N:
        print(f"Error: k must be <= N. You entered k={k}, N={N}.")
        return

    # 3) Read N points (x then y), one by one
    xs = np.empty(N, dtype=float)
    ys = np.empty(N, dtype=float)

    for i in range(N):
        x_i = read_float(f"Point {i+1}/{N} - enter x: ")
        y_i = read_float(f"Point {i+1}/{N} - enter y: ")
        xs[i] = x_i
        ys[i] = y_i

    # 4) Read query X
    x_query = read_float("Enter query X: ")

    # Compute and print result
    y_pred = knn_regression_1d(xs, ys, x_query, k)
    print(f"Predicted Y (k-NN regression, k={k}): {y_pred}")

if __name__ == "__main__":
    main()