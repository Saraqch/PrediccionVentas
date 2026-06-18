import math

def mse_loss(y_pred, y_true):
    # y_pred and y_true are matrices of same shape
    total_loss = 0.0
    count = 0
    for r in range(len(y_pred)):
        for c in range(len(y_pred[0])):
            total_loss += (y_pred[r][c] - y_true[r][c])**2
            count += 1
    return total_loss / count

def mse_loss_der(y_pred, y_true):
    grad = []
    count = len(y_pred) * len(y_pred[0])
    for r in range(len(y_pred)):
        row = []
        for c in range(len(y_pred[0])):
            row.append(2 * (y_pred[r][c] - y_true[r][c]) / count)
        grad.append(row)
    return grad

def cross_entropy_loss(y_pred, y_true):
    # Assumes y_pred is softmaxed and y_true is one-hot
    # Both are column vectors
    loss = 0.0
    for i in range(len(y_pred)):
        p = max(min(y_pred[i][0], 0.999999), 1e-10)
        loss += -y_true[i][0] * math.log(p)
    return loss

def cross_entropy_loss_der(y_pred, y_true):
    # Derivada de Cross Entropy con Softmax es y_pred - y_true
    grad = []
    for i in range(len(y_pred)):
        grad.append([y_pred[i][0] - y_true[i][0]])
    return grad
