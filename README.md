# 🔍 Static Scope — Code Scoping Issue Detector

A machine learning–powered web application that analyzes code snippets and detects **static scoping issues** across multiple programming languages. Built with Flask and a trained ML classifier.

---

## 🚀 Features

- 🧠 **ML-based detection** — uses a trained model to predict scoping issues with probability scores
- 🌐 **Multi-language support** — works with Python, Java, and C++
- ⚠️ **Severity grading** — classifies issues as Low, Medium, or High
- 🖥️ **Web interface** — clean browser-based UI to paste and analyze code
- ⚡ **Auto language detection** — automatically identifies the programming language

---

## 🗂️ Project Structure

```
Static_scope/
│
├── app.py               # Main Flask application
├── model/
│   ├── model.pkl        # Trained ML classifier
│   └── scaler.pkl       # Feature scaler
├── parsers/
│   ├── python_parser.py # Feature extractor for Python
│   ├── java_parser.py   # Feature extractor for Java
│   └── cpp_parser.py    # Feature extractor for C++
├── templates/
│   └── main.html        # Frontend UI
├── data/                # Training data
└── notebook/            # Jupyter notebooks for model training
```

---

## 🛠️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Saanchi0505/Static_scope.git
cd Static_scope
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> If you don't have a `requirements.txt`, install manually:
> ```bash
> pip install flask numpy joblib scikit-learn
> ```

### 3. Run the application

```bash
python app.py
```

Then open your browser and go to: `http://127.0.0.1:5000`

---

## 📊 How It Works

1. User pastes a code snippet into the web interface
2. The app **auto-detects the language** (Python, Java, or C++)
3. The appropriate **parser extracts feature vectors** from the code
4. The trained **ML model predicts** whether a scoping issue exists
5. A **severity score** (Low / Medium / High) is returned based on probability

### Severity Thresholds

| Probability | Severity |
|-------------|----------|
| ≥ 0.75      | 🔴 High  |
| ≥ 0.40      | 🟡 Medium |
| < 0.40      | 🟢 Low   |

---

## 🔌 API Usage

You can also use the `/predict` endpoint directly:

**POST** `/predict`

```json
{
  "code": "def foo():\n    x = 10\n    def bar():\n        print(x)\n    bar()"
}
```

**Response:**

```json
{
  "language": "Python",
  "prediction": 1,
  "probability": 0.83,
  "severity": "High"
}
```

---

## 🧪 Model Training

The model was trained on labeled code samples stored in the `data/` directory. See the `notebook/` folder for the training pipeline, feature engineering steps, and evaluation metrics.

---

## 🤝 Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

## 👩‍💻 Author

**Saanchi** — [GitHub Profile](https://github.com/Saanchi0505)
