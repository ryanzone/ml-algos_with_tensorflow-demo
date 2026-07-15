import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

start_time = time.perf_counter()

# Generate data
np.random.seed(0)
x = np.linspace(0, 10, 100)
y = 3 * x + 2 + np.random.normal(0, 3, 100)

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(x_train.reshape(-1, 1), y_train)

# Predict
y_pred = model.predict(x_test.reshape(-1, 1))

end_time = time.perf_counter()

# Sort for plotting
sorted_idx = np.argsort(x_test)
x_sorted = x_test[sorted_idx]
y_sorted = y_pred[sorted_idx]

# Plot
sns.set_style("whitegrid")
plt.figure(figsize=(8, 6))

sns.scatterplot(x=x_train, y=y_train, color="blue", label="Training Data")
sns.scatterplot(x=x_test, y=y_test, color="red", label="Testing Data")
plt.plot(x_sorted, y_sorted, color="green", linewidth=2,
         label="Regression Line")

plt.title("Linear Regression")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()

print(f"Execution Time: {(end_time-start_time)*1000:.3f} ms")

plt.show()