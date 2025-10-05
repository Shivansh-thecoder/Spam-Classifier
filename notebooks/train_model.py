import numpy as np
import pandas as pd



df = pd.read_csv("notebooks/spam.csv", encoding="latin-1")
df=df[['v1','v2']]
df.columns=['label','message']
df['label']=np.where(df['label']=='ham',0,1)

print(df.head())
print("Dataset size:",df.shape)

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

X=df['message']
y=df['label']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
vectorizer=CountVectorizer()
X_train_vec=vectorizer.fit_transform(X_train)
X_test_vec=vectorizer.transform(X_test)
print("Vectorization complete!")
print("Number of features:", X_train_vec.shape[1])

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score

model=LogisticRegression(max_iter=1000)
model.fit(X_train_vec,y_train)

y_pred=model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nModel Performance:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

import pickle
with open('model.pkl','wb') as f:
    pickle.dump(model,f)

with open('vectorizer.pkl','wb') as f:
    pickle.dump(vectorizer,f)

print("\n✅ Model and vectorizer saved successfully!")