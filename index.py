from LR import LinearRegression
from MSE import mean_squared_error
import numpy as np
import pandas as pd

DF = pd.read_csv('./Salary_dataset.csv')
x = DF[:20]['YearsExperience'].to_numpy()
y = DF[:20]['Salary'].to_numpy()

x_test = DF[20:]['YearsExperience'].to_numpy()
y_test = DF[20:]['Salary'].to_numpy()

model = LinearRegression()

model.fit(x, y)

predicted_results = model.predict(x_test)
score = mean_squared_error(y_test, predicted_results)

print(score)
