import matplotlib.pyplot as plt


def check_data(x, y, x_star):
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) < 3:
        raise ValueError("At least three nodes are required")

    for i in range(len(x) - 1):
        if x[i + 1] <= x[i]:
            raise ValueError("Nodes must be strictly increasing")

    if x_star not in x:
        raise ValueError("The caluclate point must coincide with a table node")

    index = x.index(x_star)

    if index < 1 or index + 2 >= len(x):
        raise ValueError(
            "The selected node must have two neighbors on the right and one on the left"
        )

    return index


# Первая производная по линейной аппроксимации
def first_derivative_linear(x, y, i):
    return (y[i + 1] - y[i]) / (x[i + 1] - x[i])


# Первая производная по квадратичной аппроксимации
def first_derivative_quadratic(x, y, i, x_star):
    slope_1 = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    slope_2 = (y[i + 2] - y[i + 1]) / (x[i + 2] - x[i + 1])

    second_difference = (slope_2 - slope_1) / (x[i + 2] - x[i])

    result = slope_1 + second_difference * (2 * x_star - x[i] - x[i + 1])
    return result


# Вторая производная по квадратичной аппроксимации
def second_derivative_quadratic(x, y, i):
    slope_1 = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    slope_2 = (y[i + 2] - y[i + 1]) / (x[i + 2] - x[i + 1])

    result = 2 * (slope_2 - slope_1) / (x[i + 2] - x[i])

    return result


def quadratic_through(xs, ys, t):
    x0, x1, x2 = xs
    y0, y1, y2 = ys
    return (
        y0 * (t - x1) * (t - x2) / ((x0 - x1) * (x0 - x2))
        + y1 * (t - x0) * (t - x2) / ((x1 - x0) * (x1 - x2))
        + y2 * (t - x0) * (t - x1) / ((x2 - x0) * (x2 - x1))
    )


def plot_derivatives(x, y, index, x_star, first_left, first_right):
    left_nodes = [index - 1, index, index + 1]
    right_nodes = [index, index + 1, index + 2]

    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, zorder=3, label="Table data")

    # Параболы, по которым считаются производные слева и справа от x*
    steps = 100
    x_left = [
        x[index - 1] + (x[index + 1] - x[index - 1]) * k / steps
        for k in range(steps + 1)
    ]
    y_left = [
        quadratic_through([x[j] for j in left_nodes], [y[j] for j in left_nodes], t)
        for t in x_left
    ]
    plt.plot(x_left, y_left, color="tab:blue", alpha=0.6, label="Parabola (left)")

    x_right = [
        x[index] + (x[index + 2] - x[index]) * k / steps for k in range(steps + 1)
    ]
    y_right = [
        quadratic_through([x[j] for j in right_nodes], [y[j] for j in right_nodes], t)
        for t in x_right
    ]
    plt.plot(x_right, y_right, color="tab:orange", alpha=0.6, label="Parabola (right)")

    # Линейные секущие на соседних интервалах
    plt.plot(
        [x[index - 1], x[index]],
        [y[index - 1], y[index]],
        ":",
        color="tab:blue",
        linewidth=2,
        label="Secant (left)",
    )
    plt.plot(
        [x[index], x[index + 1]],
        [y[index], y[index + 1]],
        ":",
        color="tab:orange",
        linewidth=2,
        label="Secant (right)",
    )

    # Касательные в x*, построенные по квадратичным производным
    span = [x_star - 0.5, x_star + 0.5]
    y_star = y[index]
    plt.plot(
        span,
        [y_star + first_left * (s - x_star) for s in span],
        "--",
        color="tab:blue",
        label="Tangent (quadratic, left)",
    )
    plt.plot(
        span,
        [y_star + first_right * (s - x_star) for s in span],
        "--",
        color="tab:orange",
        label="Tangent (quadratic, right)",
    )
    plt.scatter([x_star], [y_star], color="red", zorder=4, label=f"x* = {x_star}")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Numerical differentiation: secants, tangents and parabolas")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    x = [0.0, 1.0, 2.0, 3.0, 4.0]

    y = [0.0, 2.0, 3.4142, 4.7321, 6.0]

    x_star = 2.0

    print("NUMERICAL DIFFERENTIATION")
    print("\nInput data:")

    print(f"{'i':>5}{'x_i':>12}{'y_i':>12}")

    for i in range(len(x)):
        print(f"{i:>5}{x[i]:>12.4f}{y[i]:>12.4f}")

    index = check_data(x, y, x_star)

    print(f"\nCalculation point: x* = {x_star:.4f}")

    # Левая аппроксимация
    # Индекс первого узла левого интервала
    left_i = index - 1

    # Первая производная по линейной формуле
    first_left_linear = first_derivative_linear(x, y, left_i)

    # Первая производная по квадратичной формуле
    first_left = first_derivative_quadratic(x, y, left_i, x_star)

    # Вторая производная по квадратичной формуле
    second_left = second_derivative_quadratic(x, y, left_i)

    # Правая аппроксимация
    # Индекс первого узла правого интервала
    right_i = index

    # Первая производная по линейной формуле
    first_right_linear = first_derivative_linear(x, y, right_i)

    # Первая производная по квадратичной формуле
    first_right = first_derivative_quadratic(x, y, right_i, x_star)

    # Вторая производная по квадратичной формуле
    second_right = second_derivative_quadratic(x, y, right_i)

    print("\nLinear approximation:")

    print(f"Left first derivative  = " f"{first_left_linear:.10f}")

    print(f"Right first derivative = " f"{first_right_linear:.10f}")

    print("\nQuadratic approximation:")

    print(f"Left interval [{x[left_i]}, {x[left_i + 1]}]:")

    print(f"First derivative  = {first_left:.10f}")
    print(f"Second derivative = {second_left:.10f}")

    print(f"\nRight interval [{x[right_i]}, {x[right_i + 1]}]:")

    print(f"First derivative  = {first_right:.10f}")
    print(f"Second derivative = {second_right:.10f}")

    plot_derivatives(x, y, index, x_star, first_left, first_right)


if __name__ == "__main__":
    main()
