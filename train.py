import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

chunks = []
for chunk in pd.read_csv("PS_20174392719_1491204439457_log.csv", chunksize=500000):
    chunks.append(chunk[chunk["type"].isin(["TRANSFER", "CASH_OUT"])])
df = pd.concat(chunks)
df = df.sample(500000, random_state=42)

df["hour"] = df["step"] % 24
df["errorOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
df["errorDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
df["type"] = df["type"].map({"TRANSFER": 0, "CASH_OUT": 1})

features = ["type", "amount", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest", "hour",
            "errorOrig", "errorDest"]
X, y = df[features], df["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_train, y_train)

model = XGBClassifier(n_estimators=200, max_depth=6, eval_metric="logloss")
model.fit(X_sm, y_sm)

pred = model.predict(X_test)
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, digits=3))

joblib.dump(model, "fraud_model.pkl")
print("Model saved")