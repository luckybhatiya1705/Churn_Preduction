from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the model verbatim as requested
with open('churnpridection.pkl', 'rb') as file:
    model = pickle.load(file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Retrieve features from the HTML form
    features = [float(x) for x in request.form.values()]
    final_features = np.array([features])
    
    # Make prediction (the model expects 10 input features)
    prediction = model.predict(final_features)
    
    # Sigmoid output threshold for binary classification
    result = "High Churn Risk" if prediction[0][0] > 0.5 else "Low Churn Risk"
    
    return render_template('index.html', prediction_text=f'Customer Status: {result}')

if __name__ == "__main__":
    app.run(debug=True)
