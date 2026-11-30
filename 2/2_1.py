# Методы простых итераций и метод Ньютона для решения нелинейного уравнения

# Функция и ее производная
import math
import matplotlib.pyplot as plt


def f(x):
    return x * math.exp(x) + x * x - 1


# Производная
def f_derivative(x):
    return math.exp(x) * (x + 1) + 2 * x


# Функция для простой итерации
def phi(x):
    return x - 0.25 * f(x)


def phi_derivative(x):
    return 1 - 0.25 * f_derivative(x)


def plot_function():
    x_values = []
    y_values = []

    x = 0.0
    while x <= 0.8:
        x_values.append(x)
        y_values.append(f(x))
        x += 0.01

    plt.axhline(0, linewidth=1)
    plt.plot(x_values, y_values)

    plt.axvline(0.4, linestyle="--")
    plt.axvline(0.5, linestyle="--")

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("График функции f(x) = x * e^x + x^2 - 1")
    plt.grid()

    plt.show()


# Метод простой итерации
def simple_iteration(x0, epsilon, q, iterations=1_000):
    x = x0
    history = []

    for iteration in range(1, iterations + 1):
        x_new = phi(x)
        difference = abs(x_new - x)

        error_estimate = q / (1 - q) * difference
        history.append((iteration, x_new, f(x_new), difference, error_estimate))
        if error_estimate <= epsilon:
            return x_new, history
        x = x_new

    raise ValueError(
        "Метод простой итерации не сошелся за заданное количество итераций"
    )


# Метод Ньютона
def newton_method(x0, epsilon, max_iterations=1_000):
    x = x0
    history = []

    for iteration in range(1, max_iterations + 1):
        x_new = x - f(x) / f_derivative(x)
        difference = abs(x_new - x)

        history.append((iteration, x_new, f(x_new), difference))

        if difference <= epsilon:
            return x_new, history

        x = x_new

    raise ValueError("Метод Ньютона не сошелся за заданное количество итераций")


def print_simple_iteration_history(history):
    print("\nMETHOD OF SIMPLE ITERATION")
    print(
        f"{'k':>5}"
        f"{'x(k)':>15}"
        f"{'f(x(k))':>15}"
        f"{'|x(k)-x(k-1)|':>20}"
        f"{'error estimate':>20}"
    )

    for k, x, fx, difference, error in history:
        print(
            f"{k:>5}"
            f"{x:>15.10f}"
            f"{fx:>15.6e}"
            f"{difference:>20.6e}"
            f"{error:>20.6e}"
        )


def print_newton_history(history):
    print("\nNEWTON METHOD")
    print(f"{'k':>5}" f"{'x(k)':>15}" f"{'f(x(k))':>15}" f"{'|x(k)-x(k-1)|':>20}")

    for k, x, fx, difference in history:
        print(f"{k:>5}" f"{x:>15.10f}" f"{fx:>15.6e}" f"{difference:>20.6e}")


# Анализ погрешности
def print_error_analysis(simple_history, newton_history, exact_root):
    print("\nERROR ANALYSIS")
    print("\nSimple iteration:")
    print(f"{'k':>5}" f"{'x(k)':>15}" f"{'actual error':>20}")

    for k, x, fx, difference, error_estimate in simple_history:
        actual_error = abs(x - exact_root)
        print(f"{k:>5}" f"{x:>15.10f}" f"{actual_error:>20.10e}")

    print("\nNewton method:")
    print(f"{'k':>5}" f"{'x(k)':>15}" f"{'actual error':>20}")

    for k, x, fx, difference in newton_history:
        actual_error = abs(x - exact_root)
        print(f"{k:>5}" f"{x:>15.10f}" f"{actual_error:>20.10e}")


def main():
    epsilon = 0.001
    a = 0.4
    b = 0.5
    x0 = (a + b) / 2

    print("SOLUTION OF NONLINEAR EQUATION")
    print("x * e^x + x^2 - 1 = 0")
    print("\nROOT LOCALIZATION")

    print(f"f({a}) = {f(a):.10f}")
    print(f"f({b}) = {f(b):.10f}")

    print(f"\nRoot interval: [{a}, {b}]")
    print(f"Initial approximation x0 = {x0}")

    print(f"\nAccuracy epsilon = {epsilon}")

    q = max(abs(phi_derivative(a)), abs(phi_derivative(b)))
    print("\nSimple iteration convergence:")
    print(f"q = {q:.6f}")

    if q < 1:
        print("q < 1")
        print("The convergence condition is satisfied.")
    else:
        print("q >= 1")
        print("The convergence condition is NOT satisfied.")

    simple_root, simple_history = simple_iteration(x0, epsilon, q)
    print_simple_iteration_history(simple_history)

    print("\nSimple iteration result:")
    print(f"x = {simple_root:.10f}")
    print(f"f(x) = {f(simple_root):.10e}")
    print(f"Number of iterations = {len(simple_history)}")

    newton_root, newton_history = newton_method(x0, epsilon)
    print_newton_history(newton_history)
    print("\nNewton result:")
    print(f"x = {newton_root:.10f}")
    print(f"f(x) = {f(newton_root):.10e}")
    print(f"Number of iterations = {len(newton_history)}")

    exact_root = 0.4781723972404767

    print(f"\nReference root = {exact_root:.10f}")

    print_error_analysis(simple_history, newton_history, exact_root)

    plot_function()


if __name__ == "__main__":
    main()
