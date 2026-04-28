import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Data read
data = pd.read_csv("house.csv")

# Input aur output
X = data[['Size', 'Bedrooms']]
y = data['Price']

# Model train
model = LinearRegression()
model.fit(X, y)

# User input
size = int(input("Enter House Size: "))
bedrooms = int(input("Enter Bedrooms: "))

# New house data
new_house = pd.DataFrame([[size, bedrooms]], columns=['Size', 'Bedrooms'])

# Prediction
price = model.predict(new_house)

print("Predicted Price =", price)

# Graph
plt.scatter(data['Size'], data['Price'], label="Old Data")

# New house point
plt.scatter(size, price[0], label="Your House", marker="x", s=100)

plt.xlabel("House Size")
plt.ylabel("Price")
plt.title("House Price Prediction Graph")
plt.legend()

plt.show()