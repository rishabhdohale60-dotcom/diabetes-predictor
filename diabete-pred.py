
# Data Load & info show
import pandas as pd

df = pd.read_csv('diabetes.csv')
print(df.head())
print(df.shape)
print(df.isnull().sum())
print(df.columns.tolist())
print(df.dtypes)

# convert 0 -replace-> avg number 
cols_with_zeros=['Glucose','BloodPressure','SkinThickness','Insulin','BMI']

for col in cols_with_zeros:
    df[col] = df[col].replace(0, df[col].mean())

print(df.describe())    

# Train_Test_Spilt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = df.drop(columns=['Outcome'])
y = df['Outcome']

X_train,X_test,y_train,y_test = train_test_split(X,y ,test_size=0.2 , random_state= 42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(X_train.shape)
print(X_test.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import numpy as np

model = LogisticRegression()
scores = cross_val_score(model , X_train,y_train, cv= 5 ,scoring = 'accuracy')

print('All 5  score : ' ,scores)
print('mean Accuracy : ' , np.mean(scores))
print('std:' , np.std(scores))


from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))



from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

rf_scores = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='accuracy')
print("Random Forest CV Scores:", rf_scores)
print("Random Forest Mean:", np.mean(rf_scores))

rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Test Accuracy:", accuracy_score(y_test, rf_pred))
print("\nClassification Report:\n", classification_report(y_test, rf_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))