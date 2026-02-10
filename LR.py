import numpy as np
class LinearRegression:

  def __init__(self, learning_rate = 0.01, epochs = 1000):
    self.learning_rate = learning_rate
    self.epochs = epochs
    self.bias = 0
    self.weight = 0

  def gradient_descent(self, m_now, b_now, X, y, n):
    # Scalar multiplication, returns a numpy array with the current bias and weight
    m_slope = -(2/n) * X * (y - (m_now * X + b_now))
    b_slope = -(2/n) * (y - (m_now * X + b_now))

    # Step size = slope * learning rate
    # New m/b = old m/b - step size
    m = m_now - m_slope.sum() * self.learning_rate
    b = b_now - b_slope.sum() * self.learning_rate

    return m, b

  def transform(self, X, y):
    self.X_mean = np.mean(X)
    self.y_mean = np.mean(y)

    self.X_std = np.std(X)
    self.y_std = np.std(y)

    X_scaled = (X - self.X_mean) / self.X_std
    y_scaled = (y - self.y_mean) / self.y_std

    return X_scaled, y_scaled


  def fit(self, X, y):
    n = len(X)

    x_scaled, y_scaled = self.transform(X,y)

    for _ in range(self.epochs):
      self.weight, self.bias = self.gradient_descent(self.weight, self.bias, x_scaled, y_scaled, n)
      if _ % 100 == 0:
        print(f"Epoch {_}")


  def predict(self, X_test):
     X_test_scaled = (X_test - self.X_mean) / self.X_std

     y_results_scaled = self.bias + (X_test_scaled * self.weight)

     return (y_results_scaled * self.y_std) + self.y_mean

