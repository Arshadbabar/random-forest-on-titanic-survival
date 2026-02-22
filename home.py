import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay)

df=pd.read_csv('data\TitanicData.csv')

df.select_dtypes(include='object').columns

df.isnull().sum()

# Feature and target variable
X=df.drop(columns='Survived')
y=df['Survived']
print('Feature:',X.shape)
print('Target:',y.shape)

# Train and test split
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42
)
print('Training size:',X_train.shape)
print('Testing size:',X_test.shape)

# Randomforest Classifier
model=RandomForestClassifier()
model.fit(X_train,y_train)
print('\nModel training is completed\n')

# Prediction
y_pred=model.predict(X_test)
print('Actual value:',y_test[:5].values)
print('prediction:',y_pred[:5])

# Evaluation matrics
ac=accuracy_score(y_test,y_pred)
pre=precision_score(y_test,y_pred)
rc=recall_score(y_test,y_pred)
f1=f1_score(y_test,y_pred)

print('\nEvaluation\n')
print('Accuracy:',ac)
print('Precision:',pre)
print('Recall',rc)
print('F1',f1)

# Confusion matrix
cm=confusion_matrix(y_test,y_pred)
cmplt=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=['Not Survived','Survivved'])
cmplt.plot(cmap='Blues')
plt.title('Confusion metrics')
plt.show()

fea_import=pd.DataFrame({
    'feature':X.columns,
    'importance':model.feature_importances_

}).sort_values(by='importance',ascending=False)

plt.figure(figsize=(6,4))
sns.barplot(x='importance',y='feature',data=fea_import,color='purple')
plt.title('Frature importance')
plt.show()

plt.figure(figsize=(6,4))

sns.countplot(x='Survived', data=df, color='blue')
plt.title('Survived Vs Not Survived')
plt.xlabel('Survived (0 = No, 1 = Yes)')
plt.ylabel('Count')
plt.savefig("survived.png")
plt.show()
