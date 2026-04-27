import numpy as np
import matplotlib.pyplot as plt

# 1. Setup and Data Generation
np.random.seed(42)
n_samples = 100
X = np.random.randint(0, 81, n_samples)
prob_fail = 1 / (1 + np.exp(-(X - 40) / 12))
y = np.random.binomial(1, prob_fail)

# 2. Preprocessing
X_mean = np.mean(X)
X_std = np.std(X)
X_norm = (X - X_mean) / X_std

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 3. Training
w = 0.0   
b = 0.0   
learning_rate = 0.1
epochs = 200
losses = []

for epoch in range(epochs):
    total_loss = 0
    total_grad_w = 0
    total_grad_b = 0
    
    for i in range(n_samples):
        z = w * X_norm[i] + b
        y_pred = sigmoid(z)
        loss = - (y[i] * np.log(y_pred + 1e-8) + (1 - y[i]) * np.log(1 - y_pred + 1e-8))
        total_loss += loss
        error = y_pred - y[i]
        total_grad_w += error * X_norm[i]
        total_grad_b += error

    w = w - learning_rate * (total_grad_w / n_samples)
    b = b - learning_rate * (total_grad_b / n_samples)
    losses.append(total_loss / n_samples)

# 4. Plotting - Loss Curve
plt.figure(figsize=(8, 5))
plt.plot(range(epochs), losses, color='red', linewidth=2)
plt.title('Training Loss Curve')
plt.xlabel('Epochs')
plt.ylabel('Average Loss (Binary Cross-Entropy)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('loss_curve.png')
plt.close()

X_test_range = np.linspace(0, 80, 300)
X_test_norm = (X_test_range - X_mean) / X_std
z_range = w * X_test_norm + b
prob_range = sigmoid(z_range)

plt.figure(figsize=(10, 6))
# Actual Data Points
plt.scatter(X, y, color='blue', alpha=0.5, label='Actual Students (0=PASS, 1=FAIL)')
# Fitted Sigmoid
plt.plot(X_test_range, prob_range, color='darkorange', linewidth=3, label='Model Probability Curve')
# Decision Boundary lines
plt.axhline(0.5, color='gray', linestyle='--')
plt.axvline(40, color='green', linestyle=':', label='Threshold (~40 days)')

plt.title('Logistic Regression Fit: Absences vs. Probability of Failure')
plt.xlabel('Number of Days Absent')
plt.ylabel('Probability of Failure')
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.savefig('sigmoid_fit.png')
plt.close()