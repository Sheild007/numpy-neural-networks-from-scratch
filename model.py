import numpy as np

class LinearRegressionNetwork:
    def __init__(self, input_size, hidden_size=None):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.theta = np.random.randn(input_size, 1) * np.sqrt(2.0 / input_size)
        self.mean = None
        self.std = None
    
    def feed_forward(self, X_b):
        # y_hat = X * theta
        return np.dot(X_b, self.theta)
    
    def l2_loss(self, groundTruth, y_hat):
        # L = (1/2N) * sum((y - y_hat)^2)
        N = groundTruth.shape[0]
        return (1 / (2 * N)) * np.sum((groundTruth - y_hat) ** 2)
    
    def compute_gradient(self, X_b, Y_b, y_hat):
        # grad_L = (1/N) * X^T * (y_hat - y)
        N = X_b.shape[0]
        return (1 / N) * X_b.T @ (y_hat - Y_b)
    
    def optimization(self, lr, grad):
        # theta = theta - lr * grad_L
        self.theta = self.theta - lr * grad



class LogisticRegressionNetwork:
    def __init__(self, input_size):
        self.input_size = input_size
        self.theta = np.random.randn(input_size, 1) * 0.01
        self.bias = np.zeros((1, 1))
        self.mean = None
        self.std = None
    
    def sigmoid(self, z):
        # sigma(z) = 1 / (1 + e^(-z))
        return 1 / (1 + np.exp(-z))
    
    def feed_forward(self, X):
        # y_hat = sigma(X * theta + b)
        z = np.dot(X, self.theta) + self.bias
        return self.sigmoid(z)
    
    def logistic_loss(self, groundTruth, y_hat):
        # L = -(1/N) * sum[y*log(y_hat) + (1-y)*log(1-y_hat)]
        epsilon = 1e-15
        y_hat = np.clip(y_hat, epsilon, 1 - epsilon)
        N = len(groundTruth)
        loss = -(1/N) * np.sum(groundTruth * np.log(y_hat) + (1 - groundTruth) * np.log(1 - y_hat))
        return loss
    
    def compute_gradient(self, X, Y, y_hat):
        # grad_theta = (1/N) * X^T * (y_hat - y), grad_bias = (1/N) * sum(y_hat - y)
        N = len(Y)
        err= y_hat - Y
        grad_theta = (1/N) * np.dot(X.T, err)
        grad_bias = (1/N) * np.sum(err)
        return grad_theta, grad_bias
    
    def optimization(self, grad_theta, grad_bias, lr):
        # theta = theta - lr * grad_theta, bias = bias - lr * grad_bias
        self.theta -= lr * grad_theta
        self.bias -= lr * grad_bias

