import math
from src.matrix_lib import create_matrix, clip_gradients

class AdamOptimizer:
    def __init__(self, params, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, max_grad_norm=5.0):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.max_grad_norm = max_grad_norm
        self.t = 0
        self.m = [create_matrix(len(p), len(p[0])) for p in params]
        self.v = [create_matrix(len(p), len(p[0])) for p in params]

    def step(self, params, grads):
        self.t += 1
        grads = clip_gradients(grads, max_norm=self.max_grad_norm)
        for i in range(len(params)):
            p = params[i]
            g = grads[i]
            m = self.m[i]
            v = self.v[i]
            for r in range(len(p)):
                for c in range(len(p[0])):
                    m[r][c] = self.beta1 * m[r][c] + (1 - self.beta1) * g[r][c]
                    v[r][c] = self.beta2 * v[r][c] + (1 - self.beta2) * (g[r][c] ** 2)
                    m_hat = m[r][c] / (1 - self.beta1 ** self.t)
                    v_hat = v[r][c] / (1 - self.beta2 ** self.t)
                    p[r][c] -= self.lr * m_hat / (math.sqrt(v_hat) + self.epsilon)
