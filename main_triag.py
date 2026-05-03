import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import f1_score

df = pd.read_csv("dataset_t.csv")

y = df["prioridade"]

#remoção de cammpo
X = df.drop(columns=["prioridade", "data", "local", "nivel_aguasentimento", "origem"])

#modificação de tipo
X[["n_pessoas", "espera"]] = np.log1p(X[["n_pessoas", "espera"]])
X = pd.get_dummies(X, columns=["sentimento", "nivel_agua"])
X[["confiavel", "necessita_medico", "vulneraveis"]] = X[["confiavel", "necessita_medico", "vulneraveis"]].astype(int)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(max_depth=10, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)

acuracia = accuracy_score(y_test, pred)
f1 = f1_score(y_test, pred, average="macro")
matriz_confusao = confusion_matrix(y_test, pred)

print(f"Acurácia: {acuracia:.4f}")
print(f"F1: {f1:.4f}")
print("Matriz de Confusão:\n", matriz_confusao)

