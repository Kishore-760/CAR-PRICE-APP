from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# load model

MODEL_PATH = os.path.join(os.path.dirname(__file__), "car_price_model.pkl")
model = joblib.load(MODEL_PATH)


@app.route("/", methods=["GET", "POST"])
def index():
    price = None

    if request.method == "POST":
        company = request.form["company"]
        year = int(request.form["year"])
        kms = int(request.form["kms"])
        fuel = request.form["fuel"]

        input_df = pd.DataFrame(
            [[company, year, kms, fuel]],
            columns=['company', 'year', 'kms_driven', 'fuel_type']
        )

        price = int(model.predict(input_df)[0])

    return render_template("index.html", price=price)

if __name__ == "__main__":
    app.run(debug=True)
