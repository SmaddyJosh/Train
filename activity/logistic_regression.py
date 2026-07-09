import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

data = {
    "Hours_Studied": [2,3,4,5,6,1,7,8,2,5],
    "Attendance": [60,70,75,80,85,50,90,95,65,78],
    "Previous_Score": [45,55,60,68,72,30,80,88,40,70],
    "Pass": [0,0,1,1,1,0,1,1,0,1]
}

df = pd.DataFrame(data)

x= df[[
    "Hours_Studied",
    "Attendance",
    "Previous_Score"
]]
y = df["Pass"]

x_train,x_test,y_train,y_test =train_test_split(
    x,y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression()

model.fit(x_train,y_train)

y_pred=model.predict(x_test)

comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

comparison


accuracy = accuracy_score(y_test,y_pred)
print("Accuracy:",accuracy)

cm=confusion_matrix(y_test,y_pred)
print(cm)

cr=classification_report(y_test,y_pred,target_names=['fail','pass'])
print(cr)

#predict new student
new_student = [[6, 85, 75]]
prediction =model.predict(new_student)
print(prediction)



