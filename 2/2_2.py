# Методы простых итераций и метод Ньютона для решения системы нелинейных уравнений

import math
import matplotlib.pyplot as plt


# Функции системы
def f1(x1, x2):
    return 2 * x1 - math.cos(x2)


def f2(x1, x2):
    return 2 * x2 - math.exp(x1)


# Функции для метода простых итераций
def phi1(x1, x2):
    return math.cos(x2) / 2


def phi2(x1, x2):
    return math.exp(x1) / 2


# Производные
def phi1_x1(x1, x2):
    return 0.0


def phi1_x2(x1, x2):
    return -math.sin(x2) / 2


def phi2_x1(x1, x2):
    return math.exp(x1) / 2


def phi2_x2(x1, x2):
    return 0.0


def vector_norm(x1, x2):
    return max(abs(x1), abs(x2))


# Проверка коэффициента сходимости
def calculate_q():
    x1_min = 0.32
    x1_max = 0.45

    x2_min = 0.65
    x2_max = 0.85

    q1 = max(
        abs(phi1_x2(x1_min, x2_min)),
        abs(phi1_x2(x1_min, x2_max)),
        abs(phi1_x2(x1_max, x2_min)),
        abs(phi1_x2(x1_max, x2_max)),
    )

    q2 = max(
        abs(phi2_x1(x1_min, x2_min)),
        abs(phi2_x1(x1_min, x2_max)),
        abs(phi2_x1(x1_max, x2_min)),
        abs(phi2_x1(x1_max, x2_max)),
    )

    q = max(q1, q2)
    return q


# Проверка отображения области
def check_mapping():
    x1_min = 0.32
    x1_max = 0.45

    x2_min = 0.65
    x2_max = 0.85

    phi1_min = min(
        phi1(x1_min, x2_min),
        phi1(x1_min, x2_max),
        phi1(x1_max, x2_min),
        phi1(x1_max, x2_max),
    )

    phi1_max = max(
        phi1(x1_min, x2_min),
        phi1(x1_min, x2_max),
        phi1(x1_max, x2_min),
        phi1(x1_max, x2_max),
    )

    phi2_min = min(
        phi2(x1_min, x2_min),
        phi2(x1_min, x2_max),
        phi2(x1_max, x2_min),
        phi2(x1_max, x2_max),
    )

    phi2_max = max(
        phi2(x1_min, x2_min),
        phi2(x1_min, x2_max),
        phi2(x1_max, x2_min),
        phi2(x1_max, x2_max),
    )

    mapping_x1 = phi1_min >= x1_min and phi1_max <= x1_max
    mapping_x2 = phi2_min >= x2_min and phi2_max <= x2_max

    return (phi1_min, phi1_max, phi2_min, phi2_max, mapping_x1, mapping_x2)


# График системы
def plot_system():
    x_values = []
    y_first = []
    y_second = []
    x = 0.0

    while x <= 0.5:
        x_values.append(x)
        if -1 <= 2 * x <= 1:
            y_first.append(math.acos(2 * x))
        else:
            y_first.append(float("nan"))

        y_second.append(math.exp(x) / 2)
        x += 0.001

    plt.figure(figsize=(8, 6))

    plt.plot(x_values, y_first, label=r"$x_2 = \arccos(2x_1)$")
    plt.plot(x_values, y_second, label=r"$x_2 = e^{x_1}/2$")

    plt.scatter([0.4], [0.7], label="Начальное приближение")
    plt.scatter([0.3737283262], [0.7265711274], label="Положительное решение")

    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.title("Графическое решение системы")
    plt.grid()
    plt.legend()
    plt.show()


# Метод простой итерации
def simple_iteration_system(x1_0, x2_0, epsilon, q, iterations=1_000):
    x1, x2 = x1_0, x2_0
    history = []

    for iteration in range(1, iterations + 1):
        x1_new = phi1(x1, x2)
        x2_new = phi2(x1, x2)

        difference = vector_norm(x1_new - x1, x2_new - x2)
        error_estimate = q / (1 - q) * difference

        residual = vector_norm(f1(x1_new, x2_new), f2(x1_new, x2_new))

        history.append(
            (iteration, x1_new, x2_new, residual, difference, error_estimate)
        )

        if error_estimate <= epsilon:
            return x1_new, x2_new, history

        x1, x2 = x1_new, x2_new

    raise ValueError(
        "Метод простой итерации не сошелся за заданное количество итераций"
    )


def jacobian(x1, x2):
    a11 = 2.0
    a12 = math.sin(x2)
    a21 = -math.exp(x1)
    a22 = 2.0

    return a11, a12, a21, a22


# Метод Ньютона
def newton_method(x1_0, x2_0, epsilon, max_iterations=1_000):
    x1, x2 = x1_0, x2_0
    history = []

    for iteration in range(1, max_iterations + 1):
        value1 = f1(x1, x2)
        value2 = f2(x1, x2)

        a11, a12, a21, a22 = jacobian(x1, x2)

        determinant = a11 * a22 - a12 * a21
        if abs(determinant) < 1e-12:
            raise ValueError("Матрица Якоби вырождена")

        # Используем правило Крамера для решения системы
        dx1 = ((-value1) * a22 - a12 * (-value2)) / determinant
        dx2 = (a11 * (-value2) - (-value1) * a21) / determinant

        x1_new = x1 + dx1
        x2_new = x2 + dx2

        difference = vector_norm(x1_new - x1, x2_new - x2)
        # Невязка
        residual = vector_norm(f1(x1_new, x2_new), f2(x1_new, x2_new))

        history.append((iteration, x1_new, x2_new, residual, difference))

        if difference <= epsilon:
            return x1_new, x2_new, history

        x1, x2 = x1_new, x2_new

    raise ValueError("Метод Ньютона не сошелся за заданное количество итераций")


def print_simple_iteration_history(history):
    print("\nMETHOD OF SIMPLE ITERATION")
    print(
        f"{'k':>5}"
        f"{'x1(k)':>15}"
        f"{'x2(k)':>15}"
        f"{'||F(x)||':>15}"
        f"{'||x(k)-x(k-1)||':>22}"
        f"{'error estimate':>20}"
    )

    for k, x1, x2, residual, difference, error in history:
        print(
            f"{k:>5}"
            f"{x1:>15.10f}"
            f"{x2:>15.10f}"
            f"{residual:>15.6e}"
            f"{difference:>22.6e}"
            f"{error:>20.6e}"
        )


def print_newton_history(history):
    print("\nNEWTON'S METHOD")
    print(
        f"{'k':>5}"
        f"{'x1(k)':>15}"
        f"{'x2(k)':>15}"
        f"{'||F(x)||':>15}"
        f"{'||x(k)-x(k-1)||':>22}"
    )

    for k, x1, x2, residual, difference in history:
        print(
            f"{k:>5}"
            f"{x1:>15.10f}"
            f"{x2:>15.10f}"
            f"{residual:>15.6e}"
            f"{difference:>22.6e}"
        )


# Анализ погрешности
def print_error_analysis(simple_history, newton_history, exact_x1, exact_x2):
    print("\nERROR ANALYSIS")
    print("\nSimple iteration:")
    print(f"{'k':>5}" f"{'x1(k)':>15}" f"{'x2(k)':>15}" f"{'actual error':>20}")

    for k, x1, x2, residual, difference, error_estimate in simple_history:
        actual_error = vector_norm(x1 - exact_x1, x2 - exact_x2)
        print(f"{k:>5}" f"{x1:>15.10f}" f"{x2:>15.10f}" f"{actual_error:>20.10e}")

    print("\nNewton method:")
    print(f"{'k':>5}" f"{'x1(k)':>15}" f"{'x2(k)':>15}" f"{'actual error':>20}")

    for k, x1, x2, residual, difference in newton_history:
        actual_error = vector_norm(x1 - exact_x1, x2 - exact_x2)
        print(f"{k:>5}" f"{x1:>15.10f}" f"{x2:>15.10f}" f"{actual_error:>20.10e}")


def main():
    epsilon = 0.001
    alpha = 2

    print("SOLUTION OF NONLINEAR SYSTEM")
    print("\nSystem:")
    print("2 * x1 - cos(x2) = 0")
    print("2 * x2 - exp(x1) = 0")
    print(f"\nAlpha = {alpha}")

    x1_0 = 0.4
    x2_0 = 0.7
    print("\nINITIAL APPROXIMATION")
    print(f"x1(0) = {x1_0}")
    print(f"x2(0) = {x2_0}")
    print(f"\nAccuracy epsilon = {epsilon}")

    print("\nSystem values at initial approximation:")
    print(f"f1(x0) = {f1(x1_0, x2_0):.10f}")
    print(f"f2(x0) = {f2(x1_0, x2_0):.10f}")

    q = calculate_q()
    print("\nSIMPLE ITERATION CONVERGENCE")
    print(f"q = {q:.6f}")
    if q < 1:
        print("q < 1")
        print("The convergence condition is satisfied.")
    else:
        print("q >= 1")
        print("The convergence condition is NOT satisfied.")

    phi1_min, phi1_max, phi2_min, phi2_max, mapping_x1, mapping_x2 = check_mapping()
    print("\nMapping of the region:")
    print(f"phi1 range = " f"[{phi1_min:.6f}, {phi1_max:.6f}]")
    print(f"phi2 range = " f"[{phi2_min:.6f}, {phi2_max:.6f}]")
    if mapping_x1 and mapping_x2:
        print("The selected region is mapped into itself.")
    else:
        print("The selected region is NOT mapped into itself.")

    simple_x1, simple_x2, simple_history = simple_iteration_system(
        x1_0, x2_0, epsilon, q
    )
    print_simple_iteration_history(simple_history)
    print("\nSimple iteration result:")
    print(f"x1 = {simple_x1:.10f}")
    print(f"x2 = {simple_x2:.10f}")
    print(f"f1(x) = " f"{f1(simple_x1, simple_x2):.10e}")
    print(f"f2(x) = " f"{f2(simple_x1, simple_x2):.10e}")
    print(f"Number of iterations = " f"{len(simple_history)}")

    newton_x1, newton_x2, newton_history = newton_method(x1_0, x2_0, epsilon)
    print_newton_history(newton_history)
    print("\nNewton result:")
    print(f"x1 = {newton_x1:.10f}")
    print(f"x2 = {newton_x2:.10f}")
    print(f"f1(x) = " f"{f1(newton_x1, newton_x2):.10e}")
    print(f"f2(x) = " f"{f2(newton_x1, newton_x2):.10e}")
    print(f"Number of iterations = " f"{len(newton_history)}")

    exact_x1 = 0.3737283262
    exact_x2 = 0.7265711274
    print("\nReference solution:")
    print(f"x1 = {exact_x1:.10f}")
    print(f"x2 = {exact_x2:.10f}")
    print_error_analysis(simple_history, newton_history, exact_x1, exact_x2)

    plot_system()


if __name__ == "__main__":
    main()
