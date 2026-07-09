from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and preprocessing objects
model = joblib.load("model/attrition_model.pkl")
encoders = joblib.load("model/encoders.pkl")
features = joblib.load("model/features.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "POST":

        data = {}

        for feature in features:

            value = request.form.get(feature)

            if feature in encoders:
                value = encoders[feature].transform([value])[0]
            else:
                value = float(value)

            data[feature] = value

        df = pd.DataFrame([data])

        prediction = model.predict(df)[0]

        result = "Employee Will Leave" if prediction == 1 else "Employee Will Stay"

        return render_template(
            "result.html",
            prediction=result
        )

    return render_template(
        "predict.html",
        features=features,
        encoders=encoders
    )


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)