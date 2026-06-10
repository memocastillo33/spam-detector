# Spam Detector

A desktop application that classifies text messages as **spam** or **ham** (not spam) using machine learning.

## How It Works

1. **Dataset** — The model trains on `spam.csv`, a labeled dataset of 20 messages tagged as `spam` or `ham`.
2. **Text Processing** — Messages are converted into numerical features using **TF-IDF** (Term Frequency–Inverse Document Frequency), which measures how important each word is relative to the entire dataset.
3. **Classification** — A **Multinomial Naive Bayes** classifier learns patterns from the TF-IDF features to distinguish spam from legitimate messages.
4. **Prediction** — Type any message into the GUI and click **Classify** to get an instant spam/ham prediction.

The trained model is saved as a `.pkl` file so it only needs to train once.

## Running

```bash
pip install pandas scikit-learn joblib
python spam_detector.py
```

A Tkinter window will open showing the model's confusion matrix and classification report. Type a message in the text field and click **Classify** to test it.

## Project Structure

```
spam_detector.py   # Main application (training + GUI)
spam.csv           # Training dataset
.gitignore         # Ignores venv, cache, and model files
```
