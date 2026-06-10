import os
import pandas as pd
import tkinter as tk
from tkinter import scrolledtext, messagebox
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib

DATA_PATH = os.path.join(os.path.dirname(__file__), "spam.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "spam_detector.pkl")


def load_data():
    if not os.path.exists(DATA_PATH):
        messagebox.showerror("File Not Found", f"Could not find file: {DATA_PATH}")
        return None

    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df = df.iloc[:, :2]
    df.columns = ["label", "text"]
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df = df.dropna()
    return df


def train_model(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", lowercase=True)),
        ("clf", MultinomialNB())
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=["ham", "spam"])
    matrix = confusion_matrix(y_test, y_pred)
    return model, report, matrix


def save_model(model):
    joblib.dump(model, MODEL_PATH)


def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


def update_results(text_widget, report, matrix):
    text_widget.config(state="normal")
    text_widget.delete("1.0", tk.END)
    text_widget.insert(tk.END, "Confusion matrix:\n")
    text_widget.insert(tk.END, f"{matrix}\n\n")
    text_widget.insert(tk.END, "Classification report:\n")
    text_widget.insert(tk.END, report)
    text_widget.config(state="disabled")


def predict_text(model, message, result_label):
    if not message.strip():
        messagebox.showwarning("Empty message", "Please enter text to classify.")
        return
    prediction = model.predict([message])[0]
    label_text = "SPAM" if prediction == 1 else "HAM (normal)"
    result_label.config(text=f"Result: {label_text}")


def create_interface(model, report, matrix):
    window = tk.Tk()
    window.title("Spam Detector")
    window.geometry("640x500")
    window.resizable(False, False)

    input_frame = tk.Frame(window, padx=10, pady=10)
    input_frame.pack(fill="x")

    tk.Label(input_frame, text="Type a message to classify:", font=("Arial", 11)).pack(anchor="w")
    input_entry = tk.Entry(input_frame, width=80, font=("Arial", 10))
    input_entry.pack(fill="x", pady=5)

    button_frame = tk.Frame(input_frame)
    button_frame.pack(fill="x", pady=5)
    result_label = tk.Label(button_frame, text="Result: ", font=("Arial", 11, "bold"))
    result_label.pack(side="left")

    predict_button = tk.Button(
        button_frame,
        text="Classify",
        command=lambda: predict_text(model, input_entry.get(), result_label),
        width=15,
        bg="#4CAF50",
        fg="white",
        font=("Arial", 10, "bold")
    )
    predict_button.pack(side="right")

    results_text = scrolledtext.ScrolledText(window, width=75, height=20, font=("Consolas", 10))
    results_text.pack(padx=10, pady=10)
    update_results(results_text, report, matrix)

    window.mainloop()


if __name__ == "__main__":
    df = load_data()
    if df is None:
        raise SystemExit(1)

    model = load_model()
    if model is None:
        model, report, matrix = train_model(df)
        save_model(model)
    else:
        _, report, matrix = train_model(df)

    create_interface(model, report, matrix)
