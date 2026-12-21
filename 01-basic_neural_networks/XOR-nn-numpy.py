import numpy as np

# Input dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=np.float64)

y = np.array([[0], [1], [1], [0]], dtype=np.float64)

# Network configuration
input_size = 2
hidden_size = 4
output_size = 1

learning_rate = 0.5
epochs = 10000

np.random.seed(42)

# weight initialization

W1 = np.random.randn(input_size, hidden_size) * 0.5
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size) * 0.5
b2 = np.zeros((1, output_size))

# Activation and loss functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def binary_cross_entropy(y_true, y_pred):
    epsilon = 1e-12

    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    loss = -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )

    return loss

# Forward propagation
def forward(X):

    Z1 = np.dot(X, W1) + b1
    A1 = sigmoid(Z1)

    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)

    return Z1, A1, Z2, A2

# Backpropagation
def backward(X, y, A1, A2):

    m = X.shape[0]

    dZ2 = A2 - y

    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    dA1 = np.dot(dZ2, W2.T)

    dZ1 = dA1 * A1 * (1 - A1)

    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    return dW1, db1, dW2, db2

# Training loop
for epoch in range(epochs):

    Z1, A1, Z2, A2 = forward(X)
    loss = binary_cross_entropy(y, A2)

    dW1, db1, dW2, db2 = backward(X, y, A1, A2)

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.6f}")


# Predictions
_, _, _, predictions = forward(X)

print("\nFinal predictions:")

for i in range(len(X)):
    predicted_class = int(predictions[i, 0] >= 0.5)

    print(
        f"Input: {X[i]} | "
        f"Probability: {predictions[i, 0]:.4f} | "
        f"Prediction: {predicted_class} | "
        f"Actual: {int(y[i, 0])}"
    )
