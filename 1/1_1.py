# var 16


def lu_decomposition(A):
    n = len(A)

    U = [row[:] for row in A]
    L = [[0.0] * n for _ in range(n)]

    for i in range(n):
        L[i][i] = 1.0

    swaps = []

    for k in range(n - 1):
        pivot_row = max(range(k, n), key=lambda i: abs(U[i][k]))

        if abs(U[pivot_row][k]) < 1e-12:
            raise ValueError("Matrix is singular")
        if pivot_row != k:
            U[k], U[pivot_row] = U[pivot_row], U[k]
            L[k][:k], L[pivot_row][:k] = L[pivot_row][:k], L[k][:k]
            swaps.append((k, pivot_row))

        for i in range(k + 1, n):
            multiplier = U[i][k] / U[k][k]
            L[i][k] = multiplier

            for j in range(k, n):
                U[i][j] -= multiplier * U[k][j]

    if abs(U[n - 1][n - 1]) < 1e-12:
        raise ValueError("Matrix is singular")

    return L, U, swaps


def forward_substitution(L, b):
    n = len(L)
    z = [0.0] * n

    for i in range(n):
        total = 0.0

        for j in range(i):
            total += L[i][j] * z[j]

        z[i] = (b[i] - total) / L[i][i]

    return z


def backward_substitution(U, z):
    n = len(U)
    x = [0.0] * n

    for i in range(n - 1, -1, -1):
        total = 0.0

        for j in range(i + 1, n):
            total += U[i][j] * x[j]

        x[i] = (z[i] - total) / U[i][i]

    return x


def solve_lu(A, b):
    L, U, swaps = lu_decomposition(A)

    return solve_with_lu(L, U, swaps, b)


def determinant(U, swaps):
    det = 1.0

    for i in range(len(U)):
        det *= U[i][i]

    if len(swaps) % 2 == 1:
        det = -det

    return det


def solve_with_lu(L, U, swaps, b):
    b_permuted = b[:]

    for k, pivot_row in swaps:
        b_permuted[k], b_permuted[pivot_row] = b_permuted[pivot_row], b_permuted[k]

    z = forward_substitution(L, b_permuted)
    x = backward_substitution(U, z)

    return x


def inverse_matrix(L, U, swaps):
    n = len(L)
    inverse = [[0.0] * n for _ in range(n)]

    for i in range(n):
        e = [0.0] * n
        e[i] = 1.0

        x = solve_with_lu(L, U, swaps, e)

        for j in range(n):
            inverse[j][i] = x[j]

    return inverse


def mat_mul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [
        [sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)] for i in range(n)
    ]


def check_lu(A, L, U, swaps):
    PA = [row[:] for row in A]
    for k, pivot_row in swaps:
        PA[k], PA[pivot_row] = PA[pivot_row], PA[k]

    LU = mat_mul(L, U)
    n = len(A)
    return max(abs(LU[i][j] - PA[i][j]) for i in range(n) for j in range(n))


def check_solution(A, x, b):
    n = len(A)
    return max(abs(sum(A[i][j] * x[j] for j in range(n)) - b[i]) for i in range(n))


def main():
    A = [
        [-5, -1, -3, -1],
        [-2, 0, 8, -4],
        [-7, -2, 2, -2],
        [2, -4, -4, 4],
    ]

    b = [18, -12, 6, -12]

    L, U, swaps = lu_decomposition(A)

    print("\nMatrix L:")
    for row in L:
        print(" ", [round(value, 6) for value in row])

    print("\nMatrix U:")
    for row in U:
        print("  ", [round(value, 6) for value in row])

    print("\nRow swaps:")
    if len(swaps) == 0:
        print("  No swaps")
    else:
        for k, pivot_row in swaps:
            print(f"  R{k + 1} <-> R{pivot_row + 1}")

    x = solve_with_lu(L, U, swaps, b)

    print("SOLUTION OF Ax = b")

    for i, value in enumerate(x):
        print(f"x{i + 1} = {value:.6f}")

    print(f"\nCheck max|A*x - b| = {check_solution(A, x, b):.2e}")

    det = determinant(U, swaps)

    print("DETERMINANT")

    print(f"det(A) = {det:.6f}")

    A_inverse = inverse_matrix(L, U, swaps)

    print("INVERSE MATRIX")

    for row in A_inverse:
        print("  ", [round(value, 6) for value in row])

    product = mat_mul(A, A_inverse)
    print("\nCHECK A * A^(-1)")
    print("A * A^(-1) =")

    for row in product:
        print("  ", [round(value, 6) for value in row])

    # проверка решения через обратную матрицу
    x_inv = [sum(A_inverse[i][j] * b[j] for j in range(len(b))) for i in range(len(b))]
    diff_inv = max(abs(x_inv[i] - x[i]) for i in range(len(x)))

    print("\nCHECK SOLUTION VIA INVERSE MATRIX")
    for i, value in enumerate(x_inv):
        print(f"x{i + 1}_inv = {value:.6f}")
    print(f"max|x_inv - x| = {diff_inv:.2e}")


if __name__ == "__main__":
    main()
