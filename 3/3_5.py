def f(x):
    return x**2 / (x**4 + 256)


# Метод средних прямоугольников
def midpoint_method(a, b, h):
    n = round((b - a) / h)
    total = 0

    for i in range(n):
        x_middle = a + (i + 0.5) * h
        total += f(x_middle)

    return h * total


# Метод трапеций
def trapezoid_method(a, b, h):
    n = round((b - a) / h)
    total = f(a) / 2

    for i in range(1, n):
        x = a + i * h
        total += f(x)

    total += f(b) / 2
    return h * total


# Метод Симпсона
def simpson_method(a, b, h):
    n = round((b - a) / h)

    if n % 2 != 0:
        raise ValueError("The number of intervals must be even for Simpsons method")
    total = f(a) + f(b)

    for i in range(1, n):
        x = a + i * h

        if i % 2 == 1:
            total += 4 * f(x)
        else:
            total += 2 * f(x)

    return (h / 3) * total


# Метод Рунге-Ромберга
def runge_romberg(F_h1, F_h2, h1, h2, p):
    k = h1 / h2
    error = abs(F_h2 - F_h1) / (k**p - 1)
    refined_value = F_h2 + (F_h2 - F_h1) / (k**p - 1)

    return error, refined_value


def main():
    a = 0.0
    b = 2.0

    h1 = 0.5
    h2 = 0.25

    # Вычисляем интеграл методом прямоугольников
    rect_h1 = midpoint_method(a, b, h1)
    rect_h2 = midpoint_method(a, b, h2)

    # Вычисляем интеграл методом трапеций
    trap_h1 = trapezoid_method(a, b, h1)
    trap_h2 = trapezoid_method(a, b, h2)

    # Вычисляем интеграл методом Симпсона
    simp_h1 = simpson_method(a, b, h1)
    simp_h2 = simpson_method(a, b, h2)

    # Порядки точности методов
    p_rect = 2
    p_trap = 2
    p_simp = 4

    # Оцениваем погрешность и уточняем результаты
    rect_error, rect_refined = runge_romberg(rect_h1, rect_h2, h1, h2, p_rect)
    trap_error, trap_refined = runge_romberg(trap_h1, trap_h2, h1, h2, p_trap)
    simp_error, simp_refined = runge_romberg(simp_h1, simp_h2, h1, h2, p_simp)

    print("NUMERICAL INTEGRATION")
    print(f"Integration interval: [{a}, {b}]")
    print(f"h1 = {h1}, h2 = {h2}")

    print("\nResults for h1:")
    print(f"Rectangles: {rect_h1:.12f}")
    print(f"Trapezoids: {trap_h1:.12f}")
    print(f"Simpson:    {simp_h1:.12f}")

    print("\nResults for h2:")
    print(f"Rectangles: {rect_h2:.12f}")
    print(f"Trapezoids: {trap_h2:.12f}")
    print(f"Simpson:    {simp_h2:.12f}")

    print("\nRunge-Romberg-Richardson results:")

    print("\nRectangles:")
    print(f"Estimated error: {rect_error:.12f}")
    print(f"Refined value:   {rect_refined:.12f}")

    print("\nTrapezoids:")
    print(f"Estimated error: {trap_error:.12f}")
    print(f"Refined value:   {trap_refined:.12f}")

    print("\nSimpson:")
    print(f"Estimated error: {simp_error:.12f}")
    print(f"Refined value:   {simp_refined:.12f}")


if __name__ == "__main__":
    main()
