# Лабораторная работа 4.1
# Методы Эйлера, Рунге-Кутты и Адамса 4-го порядка


# Правая часть первого уравнения системы:
# y1' = y2
def f(x, y):
    return y[1]


# Правая часть второго уравнения системы:
# y2' = (2*x*y2 - 2*y1) / (x^2 - 1)
def g(x, y):
    return (2 * x * y[1] - 2 * y[0]) / (x**2 - 1)


# Вектор правых частей системы
def F(x, y):
    return (f(x, y), g(x, y))


# Точное аналитическое решение задачи
def exact_solution(x):
    y = x**2 + x + 1
    dy = 2 * x + 1
    return y, dy


# Сложение векторов с умножением второго
# вектора на заданный коэффициент
def add_vectors(a, b, coefficient):
    return (a[0] + coefficient * b[0], a[1] + coefficient * b[1])


# Метод Эйлера
def euler_method(a, b, h):
    n = round((b - a) / h)

    x_values = [a]
    y_values = [(7.0, 5.0)]

    for i in range(n):
        x = x_values[-1]
        y = y_values[-1]

        # Вычисляем производные в текущей точке
        derivatives = F(x, y)

        # Формула явного метода Эйлера
        y_next = add_vectors(y, derivatives, h)
        x_next = x + h

        x_values.append(x_next)
        y_values.append(y_next)

    return x_values, y_values


# Один шаг метода Рунге-Кутты 4-го порядка
def runge_kutta_step(x, y, h):

    # Вычисляем четыре вспомогательных значения
    k1 = F(x, y)

    k2 = F(x + h / 2, add_vectors(y, k1, h / 2))

    k3 = F(x + h / 2, add_vectors(y, k2, h / 2))

    k4 = F(x + h, add_vectors(y, k3, h))

    # Вычисляем новое значение решения
    y_next = (
        y[0] + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
        y[1] + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
    )

    return y_next


# Метод Рунге-Кутты 4-го порядка
def runge_kutta_method(a, b, h):
    n = round((b - a) / h)

    x_values = [a]
    y_values = [(7.0, 5.0)]

    for i in range(n):
        x = x_values[-1]
        y = y_values[-1]

        # Выполняем один шаг метода Рунге-Кутты
        y_next = runge_kutta_step(x, y, h)
        x_next = x + h

        x_values.append(x_next)
        y_values.append(y_next)

    return x_values, y_values


# Метод Адамса 4-го порядка
def adams_method(a, b, h):
    n = round((b - a) / h)

    x_values = [a]
    y_values = [(7.0, 5.0)]

    # Метод Адамса не является самостартующим.
    # Первые три значения получаем методом Рунге-Кутты.
    for i in range(3):
        x = x_values[-1]
        y = y_values[-1]

        y_next = runge_kutta_step(x, y, h)

        x_values.append(x + h)
        y_values.append(y_next)

    # Начиная с четвертого узла используем формулу Адамса
    for i in range(3, n):
        f0 = F(x_values[i], y_values[i])
        f1 = F(x_values[i - 1], y_values[i - 1])
        f2 = F(x_values[i - 2], y_values[i - 2])
        f3 = F(x_values[i - 3], y_values[i - 3])

        y_next = (
            y_values[i][0]
            + h / 24 * (55 * f0[0] - 59 * f1[0] + 37 * f2[0] - 9 * f3[0]),
            y_values[i][1]
            + h / 24 * (55 * f0[1] - 59 * f1[1] + 37 * f2[1] - 9 * f3[1]),
        )

        x_values.append(x_values[i] + h)
        y_values.append(y_next)

    return x_values, y_values


# Оценка погрешности методом Рунге-Ромберга
def runge_romberg(coarse_values, fine_values, p):
    k = 2
    errors = []

    for i in range(len(coarse_values)):
        coarse = coarse_values[i]

        # Берем соответствующий узел мелкой сетки
        fine = fine_values[2 * i]

        error_y = abs(fine[0] - coarse[0]) / (k**p - 1)
        error_dy = abs(fine[1] - coarse[1]) / (k**p - 1)

        errors.append((error_y, error_dy))

    return errors


# Максимальная погрешность относительно точного решения
def exact_error(x_values, y_values):
    max_error_y = 0.0
    max_error_dy = 0.0

    for x, y in zip(x_values, y_values):
        exact_y, exact_dy = exact_solution(x)

        error_y = abs(y[0] - exact_y)
        error_dy = abs(y[1] - exact_dy)

        max_error_y = max(max_error_y, error_y)
        max_error_dy = max(max_error_dy, error_dy)

    return max_error_y, max_error_dy


# Вывод таблицы результатов
def print_results(name, x_values, y_values):
    print("\n" + name)
    print("-" * 75)

    print(f"{'x':>8} {'Numerical y':>16} " f"{'Exact y':>16} {'Error':>16}")

    for x, y in zip(x_values, y_values):
        exact_y, exact_dy = exact_solution(x)
        error = abs(y[0] - exact_y)

        print(f"{x:8.2f} {y[0]:16.10f} " f"{exact_y:16.10f} {error:16.10e}")


# Главная функция программы
def main():
    a = 2.0
    b = 3.0
    h = 0.1

    # Название метода, функция и порядок точности
    methods = [
        ("Euler", euler_method, 1),
        ("Runge-Kutta 4", runge_kutta_method, 4),
        ("Adams 4", adams_method, 4),
    ]

    for name, method, p in methods:

        # Решение с исходным шагом
        x1, y1 = method(a, b, h)

        # Решение с уменьшенным в два раза шагом
        x2, y2 = method(a, b, h / 2)

        # Оценка погрешности Рунге-Ромберга
        rr_errors = runge_romberg(y1, y2, p)

        # Максимальные оценки погрешности
        max_rr_y = max(error[0] for error in rr_errors)
        max_rr_dy = max(error[1] for error in rr_errors)

        # Погрешность относительно точного решения
        exact_y, exact_dy = exact_error(x1, y1)

        # Вывод таблицы результатов
        print_results(name, x1, y1)

        print("\nError estimation:")
        print(f"Runge-Romberg error for y:  {max_rr_y:.10e}")
        print(f"Runge-Romberg error for y': {max_rr_dy:.10e}")
        print(f"Exact error for y:          {exact_y:.10e}")
        print(f"Exact error for y':         {exact_dy:.10e}")

        # Вывод решения в конечной точке
        print("\nFinal numerical solution:")
        print(f"y(3)  = {y1[-1][0]:.10f}")
        print(f"y'(3) = {y1[-1][1]:.10f}")


if __name__ == "__main__":
    main()
