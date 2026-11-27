# Метод простых итераций и метод Зейделя


def matrix_norm(A):
    max_sum = 0.0

    for row in A:
        row_sum = sum(abs(value) for value in row)

        if row_sum > max_sum:
            max_sum = row_sum

    return max_sum


def vector_norm(x):
    return max(abs(value) for value in x)


def jacobi_iteration_matrix(A):
    n = len(A)
    alpha = [[0.0] * n for _ in range(n)]

    for i in range(n):
        if abs(A[i][i]) < 1e-12:
            raise ValueError(
                "Zero diagonal element. " "Cannot construct iteration method"
            )
        for j in range(n):
            if i != j:
                alpha[i][j] = -A[i][j] / A[i][i]

    return alpha


def beta_vector(A, b):
    n = len(A)
    beta = [0.0] * n

    for i in range(n):
        if abs(A[i][i]) < 1e-12:
            raise ValueError("Zero diagonal element")

        beta[i] = b[i] / A[i][i]

    return beta


def jacobi_step(A, b, x):
    n = len(A)
    x_new = [0.0] * n

    for i in range(n):
        total = 0.0

        for j in range(n):
            if i != j:
                total += A[i][j] * x[j]
        x_new[i] = (b[i] - total) / A[i][i]
    return x_new


def seidel_step(A, b, x):
    n = len(A)
    x_new = x[:]

    for i in range(n):
        total = 0.0
        for j in range(i):
            total += A[i][j] * x_new[j]

        for j in range(i + 1, n):
            total += A[i][j] * x[j]

        x_new[i] = (b[i] - total) / A[i][i]

    return x_new


def iteration_matrix_seidel(A):
    n = len(A)
    C = [[0.0] * n for _ in range(n)]
    zero_b = [0.0] * n

    for j in range(n):
        e = [0.0] * n
        e[j] = 1.0

        column = seidel_step(A, zero_b, e)

        for i in range(n):
            C[i][j] = column[i]

    return C


def simple_iterations(A, b, epsilon, max_iterations=10_000):
    n = len(A)
    alpha_matrix = jacobi_iteration_matrix(A)
    alpha = matrix_norm(alpha_matrix)
    beta = beta_vector(A, b)
    x = beta[:]
    history = []

    for iteration in range(1, max_iterations + 1):
        x_new = jacobi_step(A, b, x)
        difference = vector_norm([x_new[i] - x[i] for i in range(n)])

        if alpha < 1:
            error = alpha / (1 - alpha) * difference
        else:
            error = difference

        history.append((iteration, x_new[:], error))

        if error <= epsilon:
            return x_new, iteration, alpha, history

        x = x_new
    raise ValueError("Method did not converge within max_iterations")


def seidel(A, b, epsilon, max_iterations=10_000):
    n = len(A)
    iteration_matrix = iteration_matrix_seidel(A)
    alpha = matrix_norm(iteration_matrix)
    beta = beta_vector(A, b)
    x = beta[:]
    history = []

    for iteration in range(1, max_iterations + 1):
        x_new = seidel_step(A, b, x)
        difference = vector_norm([x_new[i] - x[i] for i in range(n)])

        if alpha < 1:
            error = alpha / (1 - alpha) * difference
        else:
            error = difference

        history.append((iteration, x_new[:], error))

        if error <= epsilon:
            return x_new, iteration, alpha, history

        x = x_new
    raise ValueError("Method did not converge within max_iterations")


def check_solution(A, b, x):
    n = len(A)
    print("\nCheck A*x = b:")

    for i in range(n):
        value = 0.0

        for j in range(n):
            value += A[i][j] * x[j]

        print(f"Equation {i + 1}: " f"A * x = {value:.6f}, " f"b = {b[i]:.6f}")


def print_solution(x):
    for i, value in enumerate(x):
        print(f"x{i + 1} = {value:.6f}")


def print_iteration_history(history):
    print(f"{'Iteration':>10} " f"{'Error':>15}")
    print("-" * 27)
    for iteration, x, error in history:
        print(f"{iteration:>10} " f"{error:>15.8f}")


def main():
    A = [
        [21, -6, -9, -4],
        [-6, 20, -4, 2],
        [-2, -7, -20, 3],
        [4, 9, 6, 24],
    ]

    b = [127, -144, 236, -5]

    epsilon = 0.01

    print("ITERATIVE METHODS FOR SOLVING Ax = b")
    print("\nAccuracy:")
    print(f"epsilon = {epsilon}")
    print("\nMatrix A:")

    for row in A:
        print("  ", row)

    print("\nVector b:")
    print("  ", b)

    x_jacobi, iterations_jacobi, alpha_jacobi, history_jacobi = simple_iterations(
        A, b, epsilon
    )
    print("1. SIMPLE ITERATIONS (JACOBI)")
    print(f"\nConvergence coefficient alpha = " f"{alpha_jacobi:.6f}")

    if alpha_jacobi < 1:
        print("Convergence condition alpha < 1: satisfied")
    else:
        print("Convergence condition alpha < 1: not satisfied")

    print("\nSolution:")
    print_solution(x_jacobi)
    print(f"\nNumber of iterations: " f"{iterations_jacobi}")
    print("\nIteration history:")

    print_iteration_history(history_jacobi)
    check_solution(A, b, x_jacobi)

    x_seidel, iterations_seidel, alpha_seidel, history_seidel = seidel(A, b, epsilon)
    print("2. SEIDEL METHOD")
    print(f"\nConvergence coefficient alpha = " f"{alpha_seidel:.6f}")

    if alpha_seidel < 1:
        print("Convergence condition alpha < 1: satisfied")
    else:
        print("Convergence condition alpha < 1: not satisfied")

    print("\nSolution:")
    print_solution(x_seidel)
    print(f"\nNumber of iterations: " f"{iterations_seidel}")
    print("\nIteration history:")

    print_iteration_history(history_seidel)
    check_solution(A, b, x_seidel)

    # сравнение методов
    print("3. COMPARISON")
    print(f"\nSimple iterations: " f"{iterations_jacobi} iterations")
    print(f"Seidel method:     " f"{iterations_seidel} iterations")

    if iterations_seidel < iterations_jacobi:
        print("\nSeidel method converged faster.")
    elif iterations_seidel > iterations_jacobi:
        print("\nSimple iterations converged faster.")
    else:
        print("\nBoth methods required the same " "number of iterations.")


if __name__ == "__main__":
    main()
