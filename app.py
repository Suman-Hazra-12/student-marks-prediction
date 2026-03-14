import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import seaborn as sns


data = pd.read_csv("Students dataset.csv")

X = data[['Study_Hours','Attendance','Previous_Marks','Assignment']]
y = data['Final_Marks']


X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)


model = LinearRegression()
model.fit(X_train,y_train)

pred = model.predict(X_test)
accuracy = r2_score(y_test,pred)


st.title("🎓 Student Marks Prediction using Machine Learning")

st.write("Enter student details to predict final marks")

study_hours = st.number_input("Study Hours", min_value=0.0, max_value=12.0, value=5.0)
attendance = st.number_input("Attendance (%)", min_value=0, max_value=100, value=75)
previous_marks = st.number_input("Previous Marks", min_value=0, max_value=100, value=60)
assignment = st.number_input("Assignment Marks", min_value=0, max_value=100, value=60)


if st.button("Predict Marks"):

    input_features = np.array([[study_hours, attendance, previous_marks, assignment]])
    prediction = model.predict(input_features)

    st.success(f"Predicted Final Marks: {prediction[0]:.2f}")


st.subheader("Model Accuracy")
st.write(f"R² Score: {accuracy:.2f}")


st.subheader("Dataset Preview")
st.write(data.head())

st.subheader("Study Hours vs Final Marks")

fig1, ax1 = plt.subplots()
ax1.scatter(data['Study_Hours'],data['Final_Marks'])
ax1.set_xlabel("Study Hours")
ax1.set_ylabel("Final Marks")
st.pyplot(fig1)


st.subheader("Attendance vs Final Marks")

fig2, ax2 = plt.subplots()
ax2.scatter(data['Attendance'],data['Final_Marks'])
ax2.set_xlabel("Attendance")
ax2.set_ylabel("Final Marks")
st.pyplot(fig2)

st.subheader("Previous Marks vs Final Marks")

fig3, ax3 = plt.subplots()
ax3.scatter(data['Previous_Marks'],data['Final_Marks'])
ax3.set_xlabel("Previous Marks")
ax3.set_ylabel("Final Marks")
st.pyplot(fig3)

st.subheader("Distribution of Final Marks")

fig4, ax4 = plt.subplots()
ax4.hist(data['Final_Marks'], bins=20)
ax4.set_xlabel("Final Marks")
ax4.set_ylabel("Number of Students")
st.pyplot(fig4)

st.subheader("Study Hours vs Final Marks (Regression)")

fig5, ax2 = plt.subplots()
sns.regplot(x="Study_Hours", y="Final_Marks", data=data, ax=ax2)

st.pyplot(fig5)

st.subheader("Feature Correlation Heatmap")

fig6, ax1 = plt.subplots()
sns.heatmap(data.corr(), annot=True, cmap="coolwarm", ax=ax1)

st.pyplot(fig6)
