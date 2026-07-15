import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

start_time = time.perf_counter()

# Generate data
np.random.seed(0)
x = np.linspace(0, 10, 100)
y = 3 * x**2 + 2 * x + np.random.normal(0, 5, 100)

x = x.reshape(-1, 1)

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Polynomial features
poly = PolynomialFeatures(degree=2)
x_train_poly = poly.fit_transform(x_train)
x_test_poly = poly.transform(x_test)

# Train model
model = LinearRegression()
model.fit(x_train_poly, y_train)

# Predict
y_pred = model.predict(x_test_poly)

end_time = time.perf_counter()

# Sort for plotting
sorted_idx = np.argsort(x_test.flatten())
x_sorted = x_test.flatten()[sorted_idx]
y_sorted = y_pred[sorted_idx]

# Plot
sns.set_style("whitegrid")
plt.figure(figsize=(8, 6))

sns.scatterplot(x=x_train.flatten(), y=y_train, color="blue",
                label="Training Data")
sns.scatterplot(x=x_test.flatten(), y=y_test, color="red",
                label="Testing Data")
plt.plot(x_sorted, y_sorted, color="green", linewidth=2,
         label="Polynomial Regression")

plt.title("Polynomial Regression")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()

print(f"Execution Time: {(end_time-start_time)*1000:.3f} ms")

plt.show()