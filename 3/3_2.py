def solve_linear_system(A, b):
    n = len(b)
    matrix = [A[i][:] + [b[i]] for i in range(n)]

    for k in range(n):
        pivot_row = max(range(k, n), key=lambda i: abs(matrix[i][k]))

        if abs(matrix[pivot_row][k]) < 1e-12:
            raise ValueError("The linear system has no unique solution")

        # swap rows
        matrix[k], matrix[pivot_row] = (matrix[pivot_row], matrix[k])

        for i in range(k + 1, n):
            factor = matrix[i][k] / matrix[k][k]

            for j in range(k, n + 1):
                matrix[i][j] -= factor * matrix[k][j]

    solution = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = 0.0
        for j in range(i + 1, n):
            total += matrix[i][j] * solution[j]

        solution[i] = (matrix[i][n] - total) / matrix[i][i]

    return solution


def check_data(x, y):
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) < 2:
        raise ValueError("At least two interpolation nodes are required")
    for i in range(len(x) - 1):
        if x[i + 1] <= x[i]:
            raise ValueError("Nodes must be strictly increasing")


# S_i(x) = a[i] + b[i]*(x-x[i]) + c[i]*(x-x[i])**2 + d[i]*(x-x[i])**3
# S''(x[0]) = 0
# S''(x[n-1]) = 0
def calculate_spline(x, y):
    check_data(x, y)
    n = len(x)
    h = [x[i + 1] - x[i] for i in range(n - 1)]
    M = [0.0] * n

    if n > 2:
        size = n - 2
        A = [[0.0] * size for _ in range(size)]
        rhs = [0.0] * size

        for i in range(1, n - 1):
            row = i - 1
            A[row][row] = 2 * (h[i - 1] + h[i])

            if row > 0:
                A[row][row - 1] = h[i - 1]

            if row < size - 1:
                A[row][row + 1] = h[i]

            rhs[row] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])

        internal_M = solve_linear_system(A, rhs)

        for i in range(1, n - 1):
            M[i] = internal_M[i - 1]
    a = []
    b = []
    c = []
    d = []

    for i in range(n - 1):
        a.append(y[i])
        b.append((y[i + 1] - y[i]) / h[i] - h[i] * (2 * M[i] + M[i + 1]) / 6)
        c.append(M[i] / 2)
        d.append((M[i + 1] - M[i]) / (6 * h[i]))

    return M, a, b, c, d


def evaluate_spline(x, a, b, c, d, x_star):
    if x_star < x[0] or x_star > x[-1]:
        raise ValueError("The evaluation point must lie inside the node interval")

    interval = len(x) - 2
    for i in range(len(x) - 1):
        if x[i] <= x_star <= x[i + 1]:
            interval = i
            break

    dx = x_star - x[interval]

    result = a[interval] + b[interval] * dx + c[interval] * dx**2 + d[interval] * dx**3

    return result, interval


def main():
    x = [0.1, 0.5, 0.9, 1.3, 1.7]
    y = [-2.2026, -0.19315, 0.79464, 1.5624, 2.2306]
    x_star = 0.8

    print("NATURAL CUBIC SPLINE INTERPOLATION")
    print("\nInterpolation nodes:")
    print(f"{'i':>5}{'x_i':>12}{'f_i':>15}")

    for i in range(len(x)):
        print(f"{i:>5}{x[i]:>12.4f}{y[i]:>15.8f}")

    M, a, b, c, d = calculate_spline(x, y)
    print("\nSecond derivatives at the nodes:")

    for i in range(len(x)):
        print(f"M[{i}] = {M[i]:.10f}")
    print("\nSpline coefficients:")

    print(f"{'Interval':>12}" f"{'a':>15}" f"{'b':>15}" f"{'c':>15}" f"{'d':>15}")

    for i in range(len(x) - 1):
        interval = f"[{x[i]}, {x[i + 1]}]"
        print(
            f"{interval:>12}"
            f"{a[i]:>15.8f}"
            f"{b[i]:>15.8f}"
            f"{c[i]:>15.8f}"
            f"{d[i]:>15.8f}"
        )

    value, interval = evaluate_spline(x, a, b, c, d, x_star)
    print("\nInterpolation result:")
    print(f"x* = {x_star:.6f}")
    print(f"Selected interval = " f"[{x[interval]}, {x[interval + 1]}]")

    print(f"S(x*) = {value:.12f}")
    print("\nSpline polynomial on the selected interval:")
    print(
        f"S(x) = {a[interval]:.10f}"
        f" + ({b[interval]:.10f})*(x - {x[interval]})"
        f" + ({c[interval]:.10f})*(x - {x[interval]})^2"
        f" + ({d[interval]:.10f})*(x - {x[interval]})^3"
    )


if __name__ == "__main__":
    main()
