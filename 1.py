import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

data = {
    'Hours_studied': [1,2,3,4.5,5,5.5,6.5,7,8,9.25],
    'Exam_score':    [10,20,30,45,50,52,65,70,80,92]
}
df = pd.DataFrame(data)

plt.scatter(df['Hours_studied'], df['Exam_score'], color='blue')
plt.title('Hours vs Score')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.grid(True)
plt.show()

X = df[['Hours_studied']]
y = df['Exam_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

plt.scatter(X, y, color='blue')
plt.plot(X, model.predict(X), color='red')  # Regression line
plt.title('Best Fit Line (Linear Regression)')
plt.xlabel('Hours studied')
plt.ylabel('Exam score')
plt.show()

hours = 2.5
predicted_score = model.predict([[hours]])
print(f"Predicted exam score for studying {hours} hours is: {predicted_score[0]:.2f}")