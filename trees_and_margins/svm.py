"""
SVM without the kernel trick
objective function: 0.5||w||² + C*∑(max(0, 1 - y * (X @ w + b)))
Due to use of hinge loss we will be using subgradient descent(similar to gradient descent except only 
non zero hinge loss contribute to the gradient)
"""
import numpy as np
import matplotlib.pyplot as plt
X = np.array([
    [-3.700, 2.800],
    [-2.800, 3.500],
    [-2.500, 1.800],
    [-4.100, 1.300],
    [-1.800, 2.900],
    [-3.100, 0.900],
    [-2.000, 3.800],
    [-4.400, 3.600],
    [-2.800, 2.500],
    [-3.500, 4.200],
    [2.400, -2.600],
    [3.400, -3.500],
    [1.700, -1.600],
    [4.000, -1.500],
    [2.800, -4.000],
    [1.000, -3.200],
    [3.600, -2.300],
    [4.200, -4.100],
    [2.000, -3.800],
    [3.100, -1.000],
    [-0.700, 2.800],
    [-0.682, -3.463],
    [-3.794, 0.182],
    [-1.540, 1.271],
    [-0.839, 4.075],
    [-2.991, -0.243],
    [-0.151, 0.841],
    [1.214, 2.000],
    [0.255, 2.766],
    [0.427, 4.280],
    [0.833, -1.495],
    [-0.643, -1.944],
    [-2.130, -3.271],
    [0.427, -4.168],
    [2.260, -0.710],
    [1.964, 0.897],
    [-1.085, -0.374],
    [-1.577, 2.206],
    [-0.692, -4.299],
    [4.485, -3.103],
    [0.944, -4.561],
    [2.629, -1.720],
    [2.469, -3.346],
    [1.546, -2.486],
    [1.251, -0.393]
], dtype=float)

y = np.array([
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, 1, 1
], dtype=float)

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)
print("Positive examples:", np.sum(y == 1))
print("Negative examples:", np.sum(y == -1))


C = 0.1
learning_rate = 0.002
epochs = 5000

n_samples, n_features = X.shape

w = np.zeros(n_features)
b = 0.0

objective_history = []

for epoch in range(epochs):
    scores = X @ w + b
    #Calculate signed margins
    margins = y * scores
    # These are the observations contributing hinge loss.
    active = margins < 1
    #Calculate gradients
    grad_w = w - C * (X.T @ (y * active))
    grad_b = -C * np.sum(y * active)
    #Gradually reduce the learning rate
    current_lr = learning_rate / np.sqrt(1 + epoch / 1000)
    #Update parameters
    w -= current_lr * grad_w
    b -= current_lr * grad_b
    #Calculate objective AFTER the update
    updated_scores = X @ w + b
    updated_margins = y * updated_scores
    hinge_losses = np.maximum(0, 1 - updated_margins)
    regularization = 0.5 * np.dot(w, w)
    total_hinge_loss = C * np.sum(hinge_losses)
    objective = regularization + total_hinge_loss
    objective_history.append(objective)

    # Print progress
    if epoch % 1000 == 0:
        print(
            f"Epoch: {epoch:5d} | "
            f"Objective: {objective:.6f} | "
            f"w: {w} | "
            f"b: {b:.6f}"
        )

scores = X @ w + b
predictions = np.where(scores >= 0, 1, -1)
accuracy = np.mean(predictions == y) * 100
margins = y * scores
hinge_losses = np.maximum(0, 1 - margins)

regularization = 0.5 * np.dot(w, w)
total_hinge_loss = C * np.sum(hinge_losses)
final_objective = regularization + total_hinge_loss

print("\n========== FINAL MODEL ==========")
print("Weight vector:", w)
print("Bias:", b)
print("Regularization term:", regularization)
print("Weighted hinge loss:", total_hinge_loss)
print("Final objective:", final_objective)
print("Training accuracy:", accuracy, "%")


#Graph
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 400),
    np.linspace(y_min, y_max, 400)
)

grid_scores = w[0] * xx + w[1] * yy + b

plt.figure(figsize=(10, 8))

# Plot the two classes
plt.scatter(
    X[y == 1, 0], X[y == 1, 1],
    color="royalblue", label="Class +1", s=55
)

plt.scatter(
    X[y == -1, 0], X[y == -1, 1],
    color="tomato", label="Class -1", s=55
)
# Draw the margins and decision boundary
plt.contour(
    xx, yy, grid_scores,
    levels=[-1, 0, 1],
    colors=["green", "black", "green"],
    linestyles=["--", "-", "--"],
    linewidths=[2, 2.5, 2]
)

plt.title("Linear Soft-Margin SVM From Scratch")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(alpha=0.25)
plt.axis("equal")
plt.show()

plt.figure(figsize=(9, 5))

plt.plot(objective_history)

plt.title("SVM Objective During Training")
plt.xlabel("Epoch")
plt.ylabel("Objective J(w, b)")
plt.grid(alpha=0.3)

plt.show()
