from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model
model_path = os.path.join("model", "house_price_model.joblib")
model = joblib.load(model_path)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    error = None

    if request.method == 'POST':
        try:
            # Get form values and convert to float
            overallqual   = float(request.form['overallqual'])
            grlivarea     = float(request.form['grlivarea'])
            totalbsmtsf   = float(request.form['totalbsmtsf'])
            garagecars    = float(request.form['garagecars'])
            fullbath      = float(request.form['fullbath'])
            yearbuilt     = float(request.form['yearbuilt'])

            # Create feature array (must match training order!)
            features = np.array([[
                overallqual,
                grlivarea,
                totalbsmtsf,
                garagecars,
                fullbath,
                yearbuilt
            ]])

            # Predict (log scale → expm1 to get price)
            pred_log = model.predict(features)[0]
            pred_price = np.expm1(pred_log)

            prediction = f"${pred_price:,.2f}"

        except (ValueError, KeyError):
            error = "Error: Please enter valid numeric values in all fields."

    return render_template('index.html', prediction=prediction, error=error)

if __name__ == '__main__':
    app.run(debug=True)