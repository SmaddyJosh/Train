import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  

data = {
    "Hours": [8, 6, 2, 3, 7, 5, 1],
    "Attendance": ["High", "High", "Low", "Medium", "High", "Medium", "Low"],
    "Assignments": ["Yes", "Yes", "No", "No", "Yes", "Yes", "No"],
    "Pass": ["Yes", "Yes", "No", "No", "Yes", "Yes", "No"]
}

df=pd.DataFrame(data)
print(df)
le_attendance=LabelEncoder()
Le_assignments=LabelEncoder()
le_Pass=LabelEncoder()

df["Attendance"] =le_attendance.fit_transform((df["Attendance"]))
df["Assignments"] =Le_assignments.fit_transform((df["Assignments"]))
df["Pass"] =le_Pass.fit_transform((df["Pass"]))

x=df.drop("Pass",axis=1)
y=df["Pass"]

model=DecisionTreeClassifier()
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)
model.fit(x_train,y_train)

new_student= [[4,2,1]]

prediction=model.predict(x_test)
result=le_Pass.inverse_transform(prediction)
print(result)
