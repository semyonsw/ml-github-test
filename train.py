import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
df = pd.read_csv("data/titanic.csv")
X = df[["pclass", "age", "fare"]].fillna(0)
y = df["survived"]
z = ["", "4", "popoxutyun"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=58)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("Accuracy:", round(model.score(X_test, y_test), 3))
