import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import f1_score

df = pd.read_csv("dataset_m.csv")

y = df["risco"]

#remoção de cammpo
X = df.drop(columns=["risco", "data", "local"])

#modificação de tipo
X[["velocidade_vento", "correnteza", "visibilidade"]] = np.log1p(X[["velocidade_vento", "correnteza", "visibilidade"]])
X = pd.get_dummies(X, columns=["terreno"])
X["obstaculos"] = X["obstaculos"].astype(int)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)

acuracia = accuracy_score(y_test, pred)
f1 = f1_score(y_test, pred, average="macro")
matriz_confusao = confusion_matrix(y_test, pred)

print(f"Acurácia: {acuracia:.4f}")
print(f"F1-score (média macro): {f1:.4f}")
print("Matriz de Confusão:\n", matriz_confusao)