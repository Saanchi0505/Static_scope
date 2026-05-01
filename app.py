from flask import Flask, request, jsonify, render_template
import numpy as np
import joblib
import os

# -----------------------------
# INIT APP
# -----------------------------
app = Flask(__name__, template_folder="templates")

# -----------------------------
# LOAD MODEL + SCALER
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model", "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "model", "scaler.pkl"))

threshold = 0.2


# -----------------------------
# IMPORT PARSERS
# -----------------------------
from parsers.python_parser import get_feature_vector as py_parser
from parsers.java_parser import parse_and_vectorize
from parsers.cpp_parser import parse_code_input


# -----------------------------
# LANGUAGE DETECTION (FIXED)
# -----------------------------
def detect_language(code):
    if "import java" in code:
        return "java"
    elif "#include" in code:
        return "cpp"
    elif "def " in code or "print(" in code:
        return "python"
    else:
        return "python"


# -----------------------------
# HOME ROUTE
# -----------------------------
@app.route("/")
def home():
    return render_template("main.html")


# -----------------------------
# PREDICTION ROUTE
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    code = data.get("code")

    if not code:
        return jsonify({"error": "No code provided"}), 400

    try:
        lang = detect_language(code)

        # -----------------------------
        # 🚨 HANDLE VERY SMALL CODE
        # -----------------------------
        if len(code.splitlines()) <= 2:
            return jsonify({
                "language": lang.capitalize(),
                "prediction": 0,
                "probability": 0.01,
                "severity": "Low"
            })

        # -----------------------------
        # FEATURE EXTRACTION
        # -----------------------------
        if lang == "python":
            vector = py_parser(code)

        elif lang == "java":
            result = parse_and_vectorize(code)
            vector = result["vector"]

        elif lang == "cpp":
            _, vec = parse_code_input(code)
            vector = vec.tolist()

        else:
            return jsonify({"error": "Unsupported language"}), 400

        
        vector = np.array(vector).reshape(1, -1)
        print("[DEBUG] Raw vector:", vector)    
        prob = float(model.predict_proba(vector)[0][1])
        print(f"[DEBUG] Lang: {lang}, Prob: {prob:.4f}")
        threshold = 0.2
        pred = 1 if prob >= threshold else 0

# balanced severity
        if prob >= 0.75:
            severity = "High"
        elif prob >= 0.4:
            severity = "Medium"
        else:
            severity = "Low"

        

        return jsonify({
            "language": lang.capitalize(),
            "prediction": int(pred),
            "probability": prob,
            "severity": severity
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# -----------------------------
# RUN APP
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)