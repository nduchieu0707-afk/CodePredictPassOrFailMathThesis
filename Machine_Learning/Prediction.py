import numpy as np

np.random.seed(42)
n_samples = 100

X = np.random.randint(0, 81, n_samples)

prob_fail = 1 / (1 + np.exp(-(X - 40) / 12))

y = np.random.binomial(1, prob_fail)

print("DATA:")
print(f"Number of students: {n_samples}")
print(f"Students who failed: {sum(y)}")
print(f"Students who passed: {n_samples - sum(y)}")
print("\nFirst 10 students:")
for i in range(10):
    print(f"  Absences {X[i]:2d} days -> {'FAIL' if y[i]==1 else 'PASS'}")

X_mean = np.mean(X)
X_std = np.std(X)
X_norm = (X - X_mean) / X_std

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

w = 0.0   
b = 0.0   
learning_rate = 0.1
epochs = 200

print("\nTRAINING:")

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
    
    if epoch % 50 == 0:
        print(f"  Epoch {epoch}: Loss = {total_loss/n_samples:.4f}")

print(f"\nTRAINING RESULTS:")
print(f"  Weight w (effect of absences): {w:.4f}")
print(f"  Bias b: {b:.4f}")

correct = 0
for i in range(n_samples):
    z = w * X_norm[i] + b
    y_pred = sigmoid(z)
    if (y_pred >= 0.5 and y[i] == 1) or (y_pred < 0.5 and y[i] == 0):
        correct += 1
accuracy = correct / n_samples
print(f"  Accuracy: {accuracy:.1%}")

print("\nPREDICTIONS FOR NEW STUDENTS:")

test_absences = [2, 5, 10, 15, 18, 36, 44, 56, 69, 72]

for days in test_absences:
    days_norm = (days - X_mean) / X_std
    z = w * days_norm + b
    prob = sigmoid(z)
    
    if prob >= 0.5:
        result = "FAIL"
    else:
        result = "PASS"
    
    print(f"  Absences {days:2d} days -> Failure probability: {prob:.1%} -> {result}")



