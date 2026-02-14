import numpy as np

class LinearRegressionNetwork:
    def __init__(self, input_size, hidden_size):
        
        self.input_size = input_size
        self.hidden_size=hidden_size
        self.output_size = 1

        #HI initialization
        self.W1=np.random.randn(self.input_size,self.hidden_size)*np.sqrt(2/self.input_size)
        self.b1=np.zeros((1,self.hidden_size))

        self.W2=np.random.randn(self.hidden_size,self.output_size)*np.sqrt(2/self.hidden_size)
        self.b2=np.zeros((1,1))

        # flatten all learanble parms in one vector theta
        self.theta = self._flatten_params()

    def _flatten_params(self):
        W1_flat = self.W1.flatten() 
        b1_flat = self.b1.flatten()  
        W2_flat = self.W2.flatten()  
        b2_flat = self.b2.flatten() 

        theta = np.concatenate([W1_flat, b1_flat, W2_flat, b2_flat])
        return theta.reshape(-1, 1)  # Shape: (d, 1)
    
    def feed_forward(self, X_b):
        # Ensure X_b has the correct shape
        if X_b.shape[1] != self.input_size:
            X_b = X_b.T
        y_hat = X_b @ self.theta
        return y_hat

    def l2_loss(self, groundTruth, y_hat):
        N = groundTruth.shape[0]
        loss = (1 / (2 * N)) * np.sum((groundTruth - y_hat) ** 2)
        return loss
       

    def compute_gradient(self, X_b, Y_b, y_hat):
       # Ensure X_b has the correct shape
        if X_b.shape[1] != self.input_size:
            X_b = X_b.T
        N =X_b.shape[0]
        grad = (1 / N) * X_b.T @ (Y_b - y_hat)
        return grad

    def optimization(self, lr, grad):
        self.theta -= lr * grad
