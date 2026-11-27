# Вспомогательные функции
def identity_matrix(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def matrix_multiply(A, B):
    n = len(A)
    m = len(B)
    p = len(B[0])
    result = [[0.0] * p for _ in range(n)]

    for i in range(n):
        for j in range(p):
            for k in range(m):
                result[i][j] += A[i][k] * B[k][j]
    return result


def vector_norm(v):
    return sum(value * value for value in v) ** 0.5


def transpose(A):
    rows = len(A)
    cols = len(A[0])

    return [[A[i][j] for i in range(rows)] for j in range(cols)]


# QR-разложение с помощью Хаусхолдера
def qr_decomposition(A):
    n = len(A)
    R = [row[:] for row in A]
    Q = identity_matrix(n)

    for k in range(n - 1):
        x = [R[i][k] for i in range(k, n)]
        norm_x = vector_norm(x)
        if norm_x < 1e-12:
            continue

        if x[0] >= 0:
            sign = 1.0
        else:
            sign = -1.0

        v = x[:]
        v[0] += sign * norm_x
        norm_v = vector_norm(v)

        if norm_v < 1e-12:
            continue
        v = [value / norm_v for value in v]

        # Применяем преобразование Хаусхолдера к R
        for j in range(k, n):
            dot = 0.0
            for i in range(k, n):
                dot += v[i - k] * R[i][j]

            for i in range(k, n):
                R[i][j] -= 2 * v[i - k] * dot

        for i in range(n):
            dot = 0.0
            for j in range(k, n):
                dot += Q[i][j] * v[j - k]

            for j in range(k, n):
                Q[i][j] -= 2 * dot * v[j - k]
    return Q, R


# Проверка
def check_qr_decomposition(A, Q, R):
    n = len(A)
    QR = matrix_multiply(Q, R)
    error_qr = 0.0

    for i in range(n):
        for j in range(n):
            error = abs(QR[i][j] - A[i][j])

            if error > error_qr:
                error_qr = error

    QT = transpose(Q)
    QTQ = matrix_multiply(QT, Q)
    E = identity_matrix(n)
    error_orthogonality = 0.0

    for i in range(n):
        for j in range(n):
            error = abs(QTQ[i][j] - E[i][j])

            if error > error_orthogonality:
                error_orthogonality = error
    return error_qr, error_orthogonality


def check_orthogonality(Q):
    QT = transpose(Q)
    product = matrix_multiply(QT, Q)

    n = len(Q)
    identity = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    return max(abs(product[i][j] - identity[i][j]) for i in range(n) for j in range(n))


# Критерий сходимости QR-алгоритма
def qr_convergence_error(A):
    n = len(A)
    max_error = 0.0

    for m in range(n - 1):
        column_sum = 0.0

        for i in range(m + 1, n):
            column_sum += A[i][m] ** 2

        column_error = column_sum**0.5
        if column_error > max_error:
            max_error = column_error
    return max_error


# QR-алгоритм
def qr_algorithm(A, epsilon, max_iterations=10_000):
    n = len(A)
    A_current = [row[:] for row in A]
    history = []

    for iteration in range(1, max_iterations + 1):
        Q, R = qr_decomposition(A_current)
        A_next = matrix_multiply(R, Q)
        error = qr_convergence_error(A_next)
        history.append((iteration, error))

        if error <= epsilon:
            return A_next, iteration, history

        A_current = A_next

    raise ValueError("QR algorithm did not converge within max_iterations")


# Извлечение СЗ
def eigenvalues_from_qr(A, epsilon):
    n = len(A)
    eigenvalues = []
    i = 0
    while i < n:
        if i == n - 1:
            eigenvalues.append(complex(A[i][i], 0.0))
            i += 1
            continue
        if abs(A[i + 1][i]) <= epsilon:
            eigenvalues.append(complex(A[i][i], 0.0))
            i += 1

        else:
            a = A[i][i]
            b = A[i][i + 1]
            c = A[i + 1][i]
            d = A[i + 1][i + 1]

            trace = a + d
            determinant = a * d - b * c
            discriminant = trace * trace - 4 * determinant

            if discriminant >= 0:
                sqrt_discriminant = discriminant**0.5
                lambda1 = (trace + sqrt_discriminant) / 2
                lambda2 = (trace - sqrt_discriminant) / 2
                eigenvalues.append(complex(lambda1, 0.0))
                eigenvalues.append(complex(lambda2, 0.0))
            else:
                sqrt_discriminant = (-discriminant) ** 0.5
                real_part = trace / 2
                imaginary_part = sqrt_discriminant / 2
                eigenvalues.append(complex(real_part, imaginary_part))
                eigenvalues.append(complex(real_part, -imaginary_part))

            i += 2
    return eigenvalues


def print_matrix(A):
    for row in A:
        print("  ", [round(value, 6) for value in row])


def print_eigenvalues(eigenvalues):
    for i, value in enumerate(eigenvalues, 1):
        real_part = value.real
        imaginary_part = value.imag

        if abs(imaginary_part) < 1e-10:
            print(f"lambda{i} = " f"{real_part:.6f}")
        else:
            if imaginary_part >= 0:
                sign = "+"
            else:
                sign = "-"

            print(
                f"lambda{i} = "
                f"{real_part:.6f} "
                f"{sign} "
                f"{abs(imaginary_part):.6f}i"
            )


def main():
    A = [
        [1, 2, 5],
        [-8, 0, -6],
        [7, -9, -7],
    ]
    epsilon = 0.01

    print("QR-DECOMPOSITION AND QR ALGORITHM")
    print("\nInitial matrix A:")
    print_matrix(A)
    print(f"\nAccuracy epsilon = " f"{epsilon}")

    Q, R = qr_decomposition(A)
    print("1. QR-DECOMPOSITION")
    print("\nMatrix Q:")
    print_matrix(Q)
    print("\nMatrix R:")
    print_matrix(R)

    error_qr, error_orthogonal = check_qr_decomposition(A, Q, R)
    print("\nQR decomposition check:")
    print(f"max|Q * R - A| = " f"{error_qr:.2e}")
    print(f"max|Q^T * Q - E| = " f"{error_orthogonal:.2e}")

    A_final, iterations, history = qr_algorithm(A, epsilon)
    print("2. QR ALGORITHM")
    print("\nFinal matrix A(k):")
    print_matrix(A_final)
    print(f"\nNumber of iterations = " f"{iterations}")
    print(f"Final convergence error = " f"{history[-1][1]:.6f}")

    print("\nIteration history:")
    print(f"{'Iteration':>10} " f"{'Error':>15}")
    for iteration, error in history:
        print(f"{iteration:>10} " f"{error:>15.8f}")

    eigenvalues = eigenvalues_from_qr(A_final, epsilon)
    print("3. EIGENVALUES")
    print_eigenvalues(eigenvalues)


if __name__ == "__main__":
    main()
