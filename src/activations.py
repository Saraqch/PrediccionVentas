import math

def sigmoid(x):
    return 1 / (1 + math.exp(-max(min(x, 20), -20)))

def sigmoid_der(x):
    s = sigmoid(x)
    return s * (1 - s)

def tanh(x):
    return math.tanh(max(min(x, 20), -20))

def tanh_der(x):
    return 1 - math.tanh(x)**2

def softmax(A):
    # A is a column vector [[v1], [v2], ...]
    max_val = max(row[0] for row in A)
    exp_A = [[math.exp(row[0] - max_val)] for row in A]
    sum_exp = sum(row[0] for row in exp_A)
    return [[row[0] / sum_exp] for row in exp_A]

def relu(x):
    return max(0, x)

def relu_der(x):
    return 1 if x > 0 else 0
