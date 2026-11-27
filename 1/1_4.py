# сдано
def mat_mul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [
        [sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)] for i in range(n)
    ]


def transpose(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def is_symmetric(A, tol=1e-12):
    n = len(A)
    return all(abs(A[i][j] - A[j][i]) <= tol for i in range(n) for j in range(i + 1, n))


def off_norm(A):
    # корень из суммы квадратов внедиагональных элементов (i < j)
    n = len(A)
    return sum(A[i][j] ** 2 for i in range(n) for j in range(i + 1, n)) ** 0.5


def jacobi(A, eps, max_iter=100000):
    n = len(A)
    A = [[float(v) for v in row] for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    history = [off_norm(A)]
    iterations = 0

    while history[-1] > eps:
        if iterations >= max_iter:
            raise ValueError("Превышено максимальное число итераций")

        # максимальный по модулю внедиагональный элемент
        p, q, mx = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(A[i][j]) > mx:
                    p, q, mx = i, j, abs(A[i][j])

        # угол вращения (через tg, без тригонометрии)
        theta = (A[q][q] - A[p][p]) / (2 * A[p][q])
        sign = 1.0 if theta >= 0 else -1.0
        t = sign / (abs(theta) + (theta * theta + 1) ** 0.5)
        c = 1 / (t * t + 1) ** 0.5
        s = t * c

        U = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        U[p][p] = c
        U[q][q] = c
        U[p][q] = s
        U[q][p] = -s

        A = mat_mul(transpose(U), mat_mul(A, U))
        V = mat_mul(V, U)

        iterations += 1
        history.append(off_norm(A))

    eigenvalues = [A[i][i] for i in range(n)]
    return eigenvalues, V, iterations, history


def residual(A, eigenvalues, V):
    # max |A*v - lambda*v| по всем собственным парам
    n = len(A)
    res = 0.0
    for k in range(n):
        for i in range(n):
            value = sum(A[i][j] * V[j][k] for j in range(n)) - eigenvalues[k] * V[i][k]
            res = max(res, abs(value))
    return res


def main():
    A = [
        [8, -3, 9],
        [-3, 8, -2],
        [9, -2, -8],
    ]
    eps = 1e-6

    n = len(A)

    if any(len(row) != n for row in A) or not is_symmetric(A):
        raise ValueError("Матрица должна быть квадратной и симметричной")
    if eps <= 0:
        raise ValueError("Точность должна быть положительной")

    eigenvalues, V, iterations, history = jacobi(A, eps)

    print("\nСобственные значения:")
    for k, value in enumerate(eigenvalues):
        print(f"lambda{k + 1} = {value:.6f}")

    print("\nСобственные векторы (столбцы V):")
    for k in range(n):
        print(f"v{k + 1} =", [round(V[i][k], 6) for i in range(n)])

    print(f"\nЧисло итераций: {iterations}")
    print(f"Невязка max|A*v - lambda*v| = {residual(A, eigenvalues, V):.2e}")

    print("\nЗависимость погрешности от номера итерации:")
    print("итерация | t(A) = норма внедиагональных")
    for k, value in enumerate(history):
        print(f"{k:8d} | {value:.2e}")

    print("\nЗависимость от заданной точности:")
    print("    eps    | итераций | невязка")
    for power in range(1, 13):
        e = 10.0 ** (-power)
        lam, Vk, it, _ = jacobi(A, e)
        print(f"  1e-{power:02d}   | {it:8d} | {residual(A, lam, Vk):.2e}")


if __name__ == "__main__":
    main()
