from flask import Flask, request, jsonify, render_template
import pickle
import os

app = Flask(__name__)

# Load model safely
model = None
vectorizer = None

if os.path.exists("model.pkl"):
    model = pickle.load(open("model.pkl", "rb"))
else:
    print("❌ model.pkl not found")

# If you don't have vectorizer, comment this
if os.path.exists("vectorizer.pkl"):
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
else:
    print("⚠ vectorizer.pkl not found")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    print("🔥 Request received")   # ADD THIS

    data = request.get_json()
    print("DATA:", data)           # ADD THIS

    tweet = data.get("tweet", "")

    transformed = vectorizer.transform([tweet])
    prediction = model.predict(transformed)[0]

    print("Prediction:", prediction)  # ADD THIS

    return jsonify({"sentiment": prediction})
if __name__ == "__main__":
    print(" Starting Flask App...")
    app.run(debug=True)