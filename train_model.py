import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Correct column names
colnames = ['preg', 'plas', 'pres', 'skin', 'test', 'mass', 'pedi', 'age', 'Y']

# 🔥 Force correct structure (ignore bad header)
df = pd.read_csv("pima-indians-diabetes.csv", names=colnames, skiprows=1)

x = df.drop('Y', axis=1)
y = df['Y']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

pickle.dump(model, open('model.pkl', 'wb'))

print("model train and save")