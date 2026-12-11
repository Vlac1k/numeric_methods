import matplotlib.pyplot as plt


# решение системы линейных уравнений методом Гаусса
def solve_linear_system(A, b):
    n = len(b)
    matrix = [A[i][:] + [b[i]] for i in range(n)]

    for k in range(n):
        pivot_row = max(range(k, n), key=lambda i: abs(matrix[i][k]))

        if abs(matrix[pivot_row][k]) < 1e-12:
            raise ValueError("The normal system has no unique solution")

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


# построение нормальной системы МНК
def least_squares_polynomial(x, y, degree):
    n = len(x)

    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if degree < 0:
        raise ValueError("Polynomial degree must be non-negative")
    if n <= degree:
        raise ValueError("There must be more data points than polynomial coefficients")
    if len(set(x)) != n:
        raise ValueError("All x values must be distinct")

    # Размер нормальной системы
    size = degree + 1

    # Создаем матрицу нормальной системы и правую часть
    A = [[0.0] * size for _ in range(size)]
    b = [0.0] * size

    for i in range(size):
        for j in range(size):
            A[i][j] = sum(value ** (i + j) for value in x)
        b[i] = sum(y[k] * x[k] ** i for k in range(n))

    print("\nNormal system:")
    for i in range(size):
        row = " ".join(f"{value:12.6f}" for value in A[i])
        print(f"[{row} ]  = {b[i]:.6f}")

    # Решаем систему и получаем коэффициенты многочлена
    coefficients = solve_linear_system(A, b)
    return coefficients


# Вычисление значения мнгочлена
def evaluate_polynomial(coefficients, x):
    result = 0.0

    for i, coefficients in enumerate(coefficients):
        result += coefficients * x**i

    return result


# Вычисление суммы квадратов ошибок
def sum_squared_errors(x, y, coefficients):
    total = 0.0

    for i in range(len(x)):
        # Вычисляем значение многочлена в исходном узле
        predicted = evaluate_polynomial(coefficients, x[i])
        error = y[i] - predicted
        total += error**2

    return total


# Вывод результатов
def print_results(degree, coefficients, error_sum):
    print(f"\nPolynomial degree: {degree}")

    # Выводим коэффициенты a0, a1, a2, ...
    for i, coefficient in enumerate(coefficients):
        print(f"a{i} = {coefficient:.10f}")

    # Формируем строку с формулой многочлена
    terms = []

    for i, coefficient in enumerate(coefficients):
        if i == 0:
            terms.append(f"({coefficient:.8f})")
        elif i == 1:
            terms.append(f"({coefficient:.8f})*x")
        else:
            terms.append(f"({coefficient:.8f})*x^{i}")

    polynomial = " + ".join(terms)

    print(f"P(x) = {polynomial}")
    print(f"Sum of squared errors = {error_sum:.10f}")


# Построение графиков
def plot_results(x, y, coefficients_1, coefficients_2):
    # Создаем много промежуточных точек для плавных линий
    left = min(x)
    right = max(x)
    number_of_points = 300

    x_smooth = [
        left + (right - left) * i / (number_of_points - 1)
        for i in range(number_of_points)
    ]

    # Вычисляем значения двух приближающих многочленов
    y_linear = [evaluate_polynomial(coefficients_1, value) for value in x_smooth]

    y_quadratic = [evaluate_polynomial(coefficients_2, value) for value in x_smooth]

    # Исходные точки, линейная и квадратичная аппроксимации
    plt.figure(figsize=(10, 6))

    plt.scatter(x, y, label="Tabulated data", marker="o")

    plt.plot(x_smooth, y_linear, label="Linear approximation")

    plt.plot(x_smooth, y_quadratic, label="Quadratic approximation")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Least Squares Polynomial Approximation")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    x = [0.1, 0.5, 0.9, 1.3, 1.7, 2.1]
    y = [-2.2026, -0.19315, 0.79464, 1.5624, 2.2306, 2.8419]

    print("LEAST SQUARES POLYNOMIAL APPROXIMATION")
    print("\nInput data:")
    print(f"{'i':>5}{'x_i':>12}{'y_i':>15}")

    for i in range(len(x)):
        print(f"{i:>5}{x[i]:>12.4f}{y[i]:>15.6f}")

    # Строим многочлен первой степени
    coefficients_1 = least_squares_polynomial(x, y, degree=1)

    # Строим многочлен второй степени
    coefficients_2 = least_squares_polynomial(x, y, degree=2)

    # Вычисляем суммы квадратов ошибок
    error_1 = sum_squared_errors(x, y, coefficients_1)

    error_2 = sum_squared_errors(x, y, coefficients_2)

    # Выводим коэффициенты и результаты
    print_results(1, coefficients_1, error_1)
    print_results(2, coefficients_2, error_2)

    # Строим общий график
    plot_results(x, y, coefficients_1, coefficients_2)


if __name__ == "__main__":
    main()
