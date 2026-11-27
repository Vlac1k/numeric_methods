# var 16
import math


def f(x):
    return math.log(x) + x


# проверка входных данных
def check_nodes(nodes):
    if len(nodes) < 2:
        raise ValueError("At least two nodes must be specified")
    if any(x <= 0 for x in nodes):
        raise ValueError("For the function ln(x), all nodes must be > 0")
    if len(set(nodes)) != len(nodes):
        raise ValueError("Interpolation nodes must be distinct")


# вычисление табличных значений
def calculate_values(nodes):
    return [f(x) for x in nodes]


# многочлен Лагранжа
def lagrange_interpolation(nodes, values, x):
    result = 0.0
    n = len(nodes)

    for i in range(n):
        term = values[i]

        for j in range(n):
            if i != j:
                term *= (x - nodes[j]) / (nodes[i] - nodes[j])

        result += term

    return result


# таблица разделенных разностей Ньютона
def divid_differences(nodes, values):
    n = len(nodes)

    table = [[0.0] * n for _ in range(n)]
    for i in range(n):
        table[i][0] = values[i]

    for j in range(1, n):
        for i in range(n - j):
            table[i][j] = (table[i + 1][j - 1] - table[i][j - 1]) / (
                nodes[i + j] - nodes[i]
            )

    return table


# многочлен Ньютона
def newton_interpolation(nodes, table, x):
    n = len(nodes)
    result = table[0][0]
    product = 1.0

    for i in range(1, n):
        product *= x - nodes[i - 1]
        result += table[0][i] * product
    return result


def print_divided_differences(nodes, values, table):
    n = len(nodes)
    print("\nDivided differences table:")
    print(
        f"{'x':>10}"
        f"{'f(x)':>15}"
        f"{'1st order':>17}"
        f"{'2nd order':>17}"
        f"{'3rd order':>17}"
    )

    for i in range(n):
        print(f"{nodes[i]:>10.4f}", end="")
        print(f"{values[i]:>15.8f}", end="")

        for j in range(1, n):
            if i < n - j:
                print(f"{table[i][j]:>17.8f}", end="")
            else:
                print(f"{'':>17}", end="")

        print()


def solve_case(name, nodes, x_star):
    check_nodes(nodes)
    values = calculate_values(nodes)
    table = divid_differences(nodes, values)

    lagrange_value = lagrange_interpolation(nodes, values, x_star)
    newton_value = newton_interpolation(nodes, table, x_star)

    exact_value = f(x_star)

    # абсолютные погрешности
    lagrange_error = abs(exact_value - lagrange_value)
    newton_error = abs(exact_value - newton_value)

    print(name)

    print("\nFunction values table:")
    print(f"{'i':>5}{'x_i':>15}{'f(x_i)':>20}")

    for i, (x, y) in enumerate(zip(nodes, values)):
        print(f"{i:>5}{x:>15.6f}{y:>20.10f}")
    print_divided_differences(nodes, values, table)

    print("\nInterpolation results:")
    print(f"x* = {x_star:.6f}")
    print(f"Exact value f(x*) = {exact_value:.12f}")

    print("\nLagrange polynomial:")
    print(f"L(x*) = {lagrange_value:.12f}")
    print(f"Absolute error = {lagrange_error:.12e}")

    print("\nNewton polynomial:")
    print(f"P(x*) = {newton_value:.12f}")
    print(f"Absolute error = {newton_error:.12e}")

    print("\nDifference between the two polynomials:")
    print(f"|L(x*) - P(x*)| = {abs(lagrange_value - newton_value):.12e}")


def main():
    x_star = 0.8
    nodes_a = [0.1, 0.5, 0.9, 1.3]
    nodes_b = [0.1, 0.5, 1.1, 1.3]

    print("Lagrange and Newton interpolation polynomials")
    print("Function: f(x) = ln(x) + x")

    solve_case("Part A", nodes_a, x_star)
    solve_case("Part B", nodes_b, x_star)


if __name__ == "__main__":
    main()
