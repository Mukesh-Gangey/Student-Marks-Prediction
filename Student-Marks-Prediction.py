import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8],
    'Marks': [10, 20, 30, 40, 50, 60, 70, 80]
}

# Create DataFrame
df = pd.DataFrame(data)

# Input and Output
X = df[['Hours']]
y = df['Marks']

# Create Linear Regression Model
model = LinearRegression()

# Train Model
model.fit(X, y)

# Predict Marks
predicted_marks = model.predict([[9]])

print("Predicted Marks for 9 study hours:", predicted_marks[0])

# Plot Graph
plt.scatter(X, y, color='blue')

plt.plot(X, model.predict(X), color='red')

plt.title("Student Marks Prediction")

plt.xlabel("Study Hours")

plt.ylabel("Marks")

plt.show()
