# сдано
def check_stability(a, b, c):
    n = len(b)

    for i in range(n):
        a_i = abs(a[i - 1]) if i > 0 else 0
        c_i = abs(c[i]) if i < n - 1 else 0

        if abs(b[i]) < a_i + c_i:
            print(
                f"В строке {i + 1} нет диагонального преобладания, устойчивость метода не гарантирована"
            )


def tridiagonal_solve(a, b, c, d):
    n = len(b)

    if len(a) != n - 1:
        raise ValueError("Неверный размер нижней диагонали")

    if len(c) != n - 1:
        raise ValueError("Неверный размер верхней диагонали")

    if len(d) != n:
        raise ValueError("Неверный размер вектора правых частей")

    check_stability(a, b, c)

    p = [0.0] * n
    q = [0.0] * n

    # прямой ход
    for i in range(n):
        a_prev = a[i - 1] if i > 0 else 0.0
        p_prev = p[i - 1] if i > 0 else 0.0
        q_prev = q[i - 1] if i > 0 else 0.0
        c_i = c[i] if i < n - 1 else 0.0

        denominator = b[i] + a_prev * p_prev
        if abs(denominator) < 1e-12:
            raise ValueError("Нулевой знаменатель в методе прогонки")

        p[i] = -c_i / denominator
        q[i] = (d[i] - a_prev * q_prev) / denominator

    # обратный ход

    x = [0.0] * n
    x[n - 1] = q[n - 1]

    for i in range(n - 2, -1, -1):
        x[i] = p[i] * x[i + 1] + q[i]

    return x


def check_solution(a, b, c, d, x):
    n = len(b)
    max_residual = 0.0

    for i in range(n):
        value = b[i] * x[i]
        if i > 0:
            value += a[i - 1] * x[i - 1]

        if i < n - 1:
            value += c[i] * x[i + 1]

        max_residual = max(max_residual, abs(value - d[i]))
    return max_residual


def main():
    a = [2, -9, -4, 7]  # нижняя диагональ
    b = [18, -9, 21, -10, 12]  # главная
    c = [-9, -4, -8, 5]  # верхняя

    # вектор правых частей
    d = [-81, 71, -39, 64, 3]

    # решение
    x = tridiagonal_solve(a, b, c, d)

    print("\nSolution:")

    for i, value in enumerate(x):
        print(f"x{i + 1} = {value:.6f}")

    print(f"\nCheck max|A*x - d| = {check_solution(a, b, c, d, x):.2e}")


if __name__ == "__main__":
    main()
