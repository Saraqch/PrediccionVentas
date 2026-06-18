import random
import math

def create_matrix(rows, cols, fill=0.0):
    return [[fill for _ in range(cols)] for _ in range(rows)]

def random_matrix(rows, cols, scale=0.1):
    return [[random.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]

def mat_mul(A, B):
    rows_A = len(A)
    cols_A = len(A[0])
    rows_B = len(B)
    cols_B = len(B[0])
    if cols_A != rows_B:
        raise ValueError(f"Incompatible dimensions: {cols_A} != {rows_B}")
    C = create_matrix(rows_A, cols_B)
    for i in range(rows_A):
        for j in range(cols_B):
            s = 0.0
            for k in range(cols_A):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C

def mat_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def mat_sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def mat_elem_mul(A, B):
    return [[A[i][j] * B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def mat_transpose(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]

def scalar_mul(s, A):
    return [[s * val for val in row] for row in A]

def apply_func(A, func):
    return [[func(val) for val in row] for row in A]

def dot_product(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def vector_norm(v):
    return math.sqrt(sum(vi * vi for vi in v))

def random_orthogonal_matrix(size):
    vectors = []
    for currentIndex in range(size):
        v = [random.uniform(-1, 1) for _ in range(size)]
        for u in vectors:
            projection = dot_product(v, u)
            v = [v[i] - projection * u[i] for i in range(size)]
        norm = vector_norm(v)
        if norm < 1e-8:
            v = [0.0 for _ in range(size)]
            v[currentIndex] = 1.0
        else:
            v = [value / norm for value in v]
        vectors.append(v)
    return mat_transpose(vectors)

def random_recurrent_gate_matrix(hidden_size, input_size):
    input_part = random_matrix(hidden_size, input_size)
    recurrent_part = random_orthogonal_matrix(hidden_size)
    result = []
    for i in range(hidden_size):
        result.append(input_part[i] + recurrent_part[i])
    return result

def random_lstm_gate_matrix(hidden_size, input_size):
    W = []
    for _ in range(4):
        W += random_recurrent_gate_matrix(hidden_size, input_size)
    return W

def gradient_global_norm(grads):
    total = 0.0
    for grad in grads:
        for row in grad:
            for value in row:
                total += value * value
    return math.sqrt(total)

def clip_gradients(grads, max_norm=5.0):
    norm = gradient_global_norm(grads)
    if norm <= max_norm:
        return grads
    scale = max_norm / (norm + 1e-8)
    return [scalar_mul(scale, g) for g in grads]
