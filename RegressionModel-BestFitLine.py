import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


dataset = pd.read_csv(r"C:\Users\smak_\Desktop\NareshITechnologies\MachineLearning-Sep19th\mywork\Sep22nd\Salary_Data.csv")


# We divide the data into X and Y

x = dataset.iloc[:, :-1]
y = dataset.iloc[:, -1]


#Splitting the data into x_train and x_test, y_train and y_test

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split (x, y, test_size = 0.20, random_state = 0)


#we are calling the first algorithm Linear Regression


from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(x_train, y_train)


# to check the model is accurate or not then we pass the x_test

y_pred = regressor.predict(x_test)

# comparing the actual data and predicted data
comparision = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print(comparision)

#lets plot a graph

plt.scatter(x_test, y_test, color = 'red') # real Salary data (testing)
plt.plot(x_train, regressor.predict(x_train), color = 'blue')  # Regression line
plt.title('Salary vs Experience (Test set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

plt.scatter(x_train, y_train, color = 'red')  # Real salary data (training)
plt.plot(x_train, regressor.predict(x_train), color = 'blue')  # Predicted regression line
plt.title('Salary vs Experience (Training set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

# ------------------------------------
m = regressor.coef_
print(m)

c = regressor.intercept_
print(c)

y_12 = m * 12 + c
print(y_12)

#-------------------------------------

# Best fit LIne here

coef = print(f"Coefficenct: {regressor.coef_}")
intercept = print(f"Intercept: {regressor.intercept_}")


# future prediction code

exp_12_future_pred = 9312 * 100 + 26780
exp_12_future_pred


bias = regressor.score(x_train, y_train)
print(bias)
               
variance = regressor.score(x_test, y_test)
print(variance)


dataset.mean()  # This will give mean of entire dataframe

dataset['Salary'].mean() #This will give us the mean of that particular column

dataset.median() # This will give median of entire dataframe

dataset['Salary'].median() # This will give us median of that particular column

dataset['Salary'].mode() # This will give us mode of that particular column

dataset.var() # This will give variance of entire dataframe

#Standard Deviation

dataset.std() # This will give you the standard deviation of the entire dataframe

# Coefficent of Variation

# for calculating cv we have to import a library first

from scipy.stats import variation

variation(dataset.values) # This will give cv of entire dataframe

# Correlation

dataset.corr() # This will give correlation of entire dataframe

dataset['Salary'].corr(dataset['YearsExperience']) # This will give us the correlation between these two attributes


#Skewness


dataset.skew() # This will give the skewness of entire dataframe

dataset['Salary'].skew() # This will give us skewness of that particular column

#Standard Error

dataset.sem() # This well give standard error os entire dataframe

dataset['Salary'].sem() # This will give us standard error of that particular column


# Z Score 
# For calculating Z- Score we have to import a library first

import scipy.stats as stats

dataset.apply(stats.zscore) # This will give Z-Score of Entire Dataframe

stats.zscore(dataset['Salary']) # This will give us the Z Score of that particular column


# Sum of Sqaure Regressor (SSR)
y_mean = np.mean(y)
SSR = np.sum((y_pred-y_mean)**2)
print(SSR)

#SSE
y = y[0:6]
SSE = np.sum((y-y_pred)**2)
print(SSE)

#SST
mean_total = np.mean(dataset.values)
SST = np.sum((dataset.values-mean_total)**2)
print(SST)

print(SSR)
print(SSE)
print(SST)


#R2 Square
r_square = 1 - (SSR/SST)
r_square


from sklearn.metrics import mean_squared_error
train_mse = mean_squared_error(y_train, regressor.predict(x_train))
test_mse = mean_squared_error(y_test, y_pred)

print(train_mse)
print(test_mse)


import pickle
filename = 'linear_regression_model.pkl'
with open(filename, 'wb') as file:
    pickle.dump(regressor, file)
    
print("Model has been pickled and saved as linear_regreeion_model")   

import os 
print(os.getcwd())










