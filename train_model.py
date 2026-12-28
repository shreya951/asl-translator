import numpy as np
import os

DATA_DIR = "asl_data"
X, y_labels = [], []

for file in sorted(os.listdir(DATA_DIR)):
    if file.endswith(".npy"):
        label = file.replace(".npy", "")
        data = np.load(os.path.join(DATA_DIR, file))
        X.extend(data)
        y_labels.extend([label] * len(data))

X = np.array(X, dtype=np.float32)
classes = sorted(list(set(y_labels)))
y = np.array([classes.index(lbl) for lbl in y_labels])

# Shuffle and split 80/20
rng = np.random.default_rng(42)
indices = rng.permutation(len(X))
X, y = X[indices], y[indices]

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 2-Layer Neural Network (Input: 1260 -> Hidden: 128 -> Output: num_classes)
input_dim = X.shape[1]
hidden_dim = 128
num_classes = len(classes)

W1 = rng.normal(0, 0.05, (input_dim, hidden_dim)).astype(np.float32)
b1 = np.zeros((1, hidden_dim), dtype=np.float32)
W2 = rng.normal(0, 0.05, (hidden_dim, num_classes)).astype(np.float32)
b2 = np.zeros((1, num_classes), dtype=np.float32)

def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

# Train for 300 epochs
lr = 0.05
Y_onehot = np.eye(num_classes, dtype=np.float32)[y_train]

for epoch in range(300):
    # Forward pass
    h = np.maximum(0, X_train @ W1 + b1)  # ReLU
    probs = softmax(h @ W2 + b2)

    # Backward pass
    dz2 = (probs - Y_onehot) / len(X_train)
    dW2 = h.T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)

    dh = dz2 @ W2.T
    dh[h <= 0] = 0
    dW1 = X_train.T @ dh
    db1 = np.sum(dh, axis=0, keepdims=True)

    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

# Evaluate accuracy on test set
h_test = np.maximum(0, X_test @ W1 + b1)
test_probs = softmax(h_test @ W2 + b2)
preds = np.argmax(test_probs, axis=1)
accuracy = np.mean(preds == y_test) * 100
print(f"Model Accuracy: {accuracy:.2f}%")

# Save weights cleanly as a NumPy archive
np.savez("asl_model.npz", W1=W1, b1=b1, W2=W2, b2=b2, classes=np.array(classes))
print("Model saved as asl_model.npz")
