
from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model
with open("heart_disease.pkl", "rb") as f:
    model = pickle.load(f)

# Categorical encoding
gender_mapping = {
    "Female": 0,
    "Male": 1
}

education_mapping = {
    "graduate": 0,
    "postgraduate": 1,
    "primaryschool": 2,
    "uneducated": 3
}

stroke_mapping = {
    "No": 0,
    "Yes": 1
}


@app.route("/")
def default_site():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def prediction():

    if request.method == "POST":

        try:
            gender = gender_mapping[request.form["Gender"]]
            age = float(request.form["age"])
            education = education_mapping[request.form["education"]]
            currentSmoker = float(request.form["currentSmoker"])
            cigsPerDay = float(request.form["cigsPerDay"])
            BPMeds = float(request.form["BPMeds"])
            prevalentStroke = stroke_mapping[request.form["prevalentStroke"]]
            prevalentHyp = float(request.form["prevalentHyp"])
            diabetes = float(request.form["diabetes"])
            totChol = float(request.form["totChol"])
            sysBP = float(request.form["sysBP"])
            diaBP = float(request.form["diaBP"])
            BMI = float(request.form["BMI"])
            heartRate = float(request.form["heartRate"])
            glucose = float(request.form["glucose"])

            # First 15 columns as independent variables
            features = [
                gender, age, education, currentSmoker,
                cigsPerDay, BPMeds, prevalentStroke,
                prevalentHyp, diabetes, totChol,
                sysBP, diaBP, BMI, heartRate, glucose
            ]

            features = np.array([features])

            result = model.predict(features)[0]

            if result == 1:
                output = "Yes"
            else:
                output = "No"

            return render_template(
                "index.html",
                prediction_text=output
            )

        except ValueError:
            return render_template(
                "index.html",
                error="Please enter valid input values."
            )

        except KeyError:
            return render_template(
                "index.html",
                error="Please select all the required fields."
            )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
