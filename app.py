from flask import Flask, render_template, request
import pickle
import numpy as np

# Load saved objects
model = pickle.load(open("svm_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get values from form
    profit = float(request.form["profit"])
    revenue = float(request.form["revenue"])
    unit_price = float(request.form["unit_price"])
    quantity = float(request.form["quantity"])
    cost_price = float(request.form["cost_price"])
    order_month = float(request.form["order_month"])

    # Arrange features (same order as training)
    features = np.array([[profit, revenue, unit_price, quantity, cost_price, order_month]])

    # Scale
    features_scaled = scaler.transform(features)

    # Predict
    prediction = model.predict(features_scaled)
    category = label_encoder.inverse_transform(prediction)[0]

    return render_template("result.html", prediction=category)

if __name__ == "__main__":
    app.run(debug=True)
