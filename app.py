from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("home.html")

@app.route('/predict')
def predict():
    return render_template("predict.html")

@app.route('/submit', methods=['POST'])
def submit():
    data = [
        float(request.form['step']),
        float(request.form['type']),
        float(request.form['amount']),
        float(request.form['oldbalanceOrg']),
        float(request.form['newbalanceOrig']),
        float(request.form['oldbalanceDest']),
        float(request.form['newbalanceDest'])
    ]

    prediction = model.predict([data])[0]

    if prediction == 1:
        result = "Fraudulent Transaction"
    else:
        result = "Not a Fraudulent Transaction"

    return render_template("submit.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)