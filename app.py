import numpy as np
from flask import Flask, request, render_template, redirect, url_for
import pickle

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html", prediction_text="")

@app.route("/predict", methods=["POST"])
def predict():
    N = float(request.form["Nitrogen"])
    P = float(request.form["Phosphorus"])
    K = float(request.form["Potassium"])
    temperature = float(request.form["Temperature"])
    humidity = float(request.form["Humidity"])
    ph = float(request.form["ph"])
    rainfall = float(request.form["Rainfall"])

    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    prediction = model.predict(features)[0]

    # 🔥 redirect instead of render
    return redirect(url_for("result", crop=prediction))

@app.route("/result")
def result():
    crop = request.args.get("crop")
    return render_template("index.html", prediction_text=crop)

if __name__ == "__main__":
    app.run(debug=True)  # 🔥 debug OFF
