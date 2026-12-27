--Heart Disease Prediction Using Decision Tree Classifier

Project Overview

The Heart Disease Prediction project is a machine learning-based web application developed using Python and Flask. It uses a **Decision Tree Classifier** to predict the possibility of heart disease based on user-provided health information.

The application accepts 15 input features through a web form and displays the prediction result.

Machine Learning Algorithm

**Decision Tree Classifier**

A Decision Tree Classifier is a supervised machine learning algorithm used for classification tasks. It makes predictions by following decision rules learned from training data.

Technologies Used

- **Programming Language:** Python
- **Machine Learning Algorithm:** Decision Tree Classifier
- **Web Framework:** Flask
- **Frontend:** HTML, CSS, JavaScript
- **Numerical Processing:** NumPy
- **Model Serialization:** Pickle

Input Features

The model uses the following 15 independent variables:

1. Gender
2. Age
3. Education
4. Current Smoker
5. Cigarettes Per Day
6. BP Medication
7. Prevalent Stroke
8. Prevalent Hypertension
9. Diabetes
10. Total Cholesterol
11. Systolic Blood Pressure
12. Diastolic Blood Pressure
13. BMI
14. Heart Rate
15. Glucose

**Target Variable:** `Heart_ stroke`
Features

- User-friendly web interface.
- Accepts 15 health-related input values.
- Uses a pre-trained Decision Tree Classification model.
- Displays the prediction result through the Flask application.
- Uses GET and POST methods for handling requests.

Project Structure

```text
Heart-Disease-Prediction/
│
├── app.py
├── heart_disease.pkl
├── templates/
│   └── index.html
└── README.md
```

Application Workflow

1. The user opens the web application.
2. The user enters the required health-related information.
3. Flask receives the input values using the POST method.
4. The input values are converted into a NumPy array.
5. The pre-trained Decision Tree Classifier processes the input.
6. The application displays the prediction result.

Future Enhancements

- Improve prediction performance through model evaluation.
- Add data visualization for health-related information.
- Improve the user interface.
- Deploy the application on a cloud platform.



B.Tech – Information Technology

