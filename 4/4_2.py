import math

# Общие параметры задачи
A = 0.0
B = math.pi / 6

Y_A = 2.0
Y_B = 2.5 - 0.5 * math.log(3)

EPS = 1e-12


# Точное решение
def exact_solution(x):
    s = math.sin(x)
    return s + 2 - s * math.log((1 + s) / (1 - s))


# Правая часть системы для метода стрельбы
# y1 = y
# y2 = y'
#
# y1' = y2
# y2' = tan(x) * y2 - 2 * y1
def F(x, y):
    return (y[1], math.tan(x) * y[1] - 2 * y[0])


# Один шаг метода Рунге-Кутты 4-го порядка
def runge_kutta_step(x, y, h):
    k1 = F(x, y)

    y2 = (y[0] + h * k1[0] / 2, y[1] + h * k1[1] / 2)
    k2 = F(x + h / 2, y2)

    y3 = (y[0] + h * k2[0] / 2, y[1] + h * k2[1] / 2)
    k3 = F(x + h / 2, y3)
    y4 = (y[0] + h * k3[0], y[1] + h * k3[1])
    k4 = F(x + h, y4)
    y_next = (
        y[0] + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
        y[1] + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
    )

    return y_next


# Решение задачи Коши для заданного начального наклона
def solve_cauchy(eta, n):
    h = (B - A) / n

    x_values = [A]
    y_values = [(Y_A, eta)]

    for i in range(n):
        x = x_values[-1]
        y = y_values[-1]

        y_next = runge_kutta_step(x, y, h)

        x_values.append(A + (i + 1) * h)
        y_values.append(y_next)

    return x_values, y_values


# Метод стрельбы
def shooting_method(n):
    eta0 = 0.0
    eta1 = 1.0

    def residual(eta):
        _, values = solve_cauchy(eta, n)
        return values[-1][0] - Y_B

    phi0 = residual(eta0)
    phi1 = residual(eta1)

    # метод секущих
    while abs(phi1) > EPS:
        if abs(phi1 - phi0) < 1e-15:
            raise ValueError("Метод секущих не сходится")

        eta2 = eta1 - phi1 * (eta1 - eta0) / (phi1 - phi0)

        eta0 = eta1
        phi0 = phi1

        eta1 = eta2
        phi1 = residual(eta1)

    x_values, y_values = solve_cauchy(eta1, n)

    return x_values, y_values, eta1


# Метод прогонки
def thomas_algorithm(lower, diagonal, upper, rhs):
    n = len(diagonal)

    c = upper.copy()
    d = diagonal.copy()
    r = rhs.copy()

    # Прямой ход
    for i in range(1, n):
        factor = lower[i] / d[i - 1]
        d[i] -= factor * c[i - 1]
        r[i] -= factor * r[i - 1]

    # Обратный ход
    result = [0.0] * n
    result[-1] = r[-1] / d[-1]

    for i in range(n - 2, -1, -1):
        result[i] = (r[i] - c[i] * result[i + 1]) / d[i]

    return result


# Конечно-разностный метод
def finite_difference_method(n):
    h = (B - A) / n
    x_values = [A + i * h for i in range(n + 1)]
    m = n - 1

    lower = [0.0] * m
    diagonal = [0.0] * m
    upper = [0.0] * m
    rhs = [0.0] * m

    for i in range(m):
        k = i + 1
        x = x_values[k]

        lower[i] = 1 / h**2 + math.tan(x) / (2 * h)
        diagonal[i] = -2 / h**2 + 2
        upper[i] = 1 / h**2 - math.tan(x) / (2 * h)

    rhs[0] -= lower[0] * Y_A
    rhs[-1] -= upper[-1] * Y_B

    inner_values = thomas_algorithm(lower, diagonal, upper, rhs)

    y_values = [Y_A] + inner_values + [Y_B]

    return x_values, y_values


# Оценка погрешности методом РУнге-Ромберга
def runge_romberg(coarse_values, fine_values, p):
    errors = []
    for i in range(len(coarse_values)):
        coarse = coarse_values[i]
        fine = fine_values[2 * i]

        error = abs(fine - coarse) / (2**p - 1)
        errors.append(error)

    return errors


# Максимальная погрешность относительно точного решения
def exact_error(x_values, y_values):
    errors = []

    for x, y in zip(x_values, y_values):
        errors.append(abs(y - exact_solution(x)))

    return max(errors)


def print_results(title, x_values, y_values):
    print("\n" + title)
    print("-" * 75)
    print(f"{'x':>12} {'Numerical':>18} " f"{'Exact':>18} {'Error':>18}")

    for x, y in zip(x_values, y_values):
        exact = exact_solution(x)
        error = abs(y - exact)

        print(f"{x:12.6f} {y:18.10f} " f"{exact:18.10f} {error:18.10e}")


def main():
    # Шаг сетки
    h = 0.1

    # Подбираем количество интервалов
    n = max(2, round((B - A) / h))

    h = (B - A) / n

    print(f"\nNumber of intervals: {n}")
    print(f"Actual grid step: {h:.10f}")
    print(f"Refined grid step: {h / 2:.10f}")

    # Метод стрельбы
    x_shoot, y_shoot, eta = shooting_method(n)

    x_shoot_fine, y_shoot_fine, _ = shooting_method(2 * n)

    # Для метода Рунге-Кутты p = 4
    rr_shoot = runge_romberg([y[0] for y in y_shoot], [y[0] for y in y_shoot_fine], 4)

    shoot_exact_error = exact_error(x_shoot, [y[0] for y in y_shoot])

    print("\nSHOOTING METHOD")
    print(f"Found initial derivative: {eta:.12f}")

    print_results("Shooting method", x_shoot, [y[0] for y in y_shoot])

    print(f"\nMaximum exact error: " f"{shoot_exact_error:.10e}")

    print(f"Runge-Romberg error: " f"{max(rr_shoot):.10e}")

    # Конечно-разностный метод
    x_fd, y_fd = finite_difference_method(n)

    x_fd_fine, y_fd_fine = finite_difference_method(2 * n)

    # Для центральных разностей p = 2
    rr_fd = runge_romberg(y_fd, y_fd_fine, 2)

    fd_exact_error = exact_error(x_fd, y_fd)

    print_results("Finite difference method", x_fd, y_fd)

    print(f"\nMaximum exact error: " f"{fd_exact_error:.10e}")

    print(f"Runge-Romberg error: " f"{max(rr_fd):.10e}")


if __name__ == "__main__":
    main()
