#  Student Marks Prediction using Machine Learning

##  Project Overview

This project predicts a student's **final marks** using Machine Learning based on several academic factors such as study hours, attendance, previous marks, and assignment scores.

The model is trained using **Linear Regression** and deployed as an interactive web application using **Streamlit**.

---

##  Features

* Predict student final marks using Machine Learning
* Interactive user input interface
* Multiple data visualizations
* Model accuracy evaluation
* Dataset preview

---

##  Machine Learning Model

The project uses **Linear Regression** from the `scikit-learn` library.

### Input Features

* Study Hours
* Attendance (%)
* Previous Marks
* Assignment Marks

### Target Variable

* Final Marks

---

##  Visualizations Included

The project includes several visualizations to analyze the dataset:

1. Study Hours vs Final Marks
2. Attendance vs Final Marks
3. Previous Marks vs Final Marks
4. Distribution of Final Marks

These visualizations help understand relationships between student performance factors.

---

##  Technologies Used

* Python
* Pandas
* Matplotlib
* Scikit-learn
* Streamlit

---

## Project Structure

```
student-marks-prediction
│
├── students_big_dataset.csv
├── app.py
├── model.ipynb
└── README.md
```

---

##  How to Run the Project

###  Install required libraries

```
pip install pandas matplotlib scikit-learn streamlit
```

###  Run the Streamlit app

```
streamlit run app.py
```

The application will open in your browser.

---

## Example Prediction

The user enters:

* Study Hours
* Attendance
* Previous Marks
* Assignment Marks

The Machine Learning model predicts the **final marks of the student**.

---

## Learning Outcome

This project demonstrates:

* Data preprocessing
* Exploratory Data Analysis
* Machine Learning model training
* Model evaluation
* Building an interactive ML application

