# Spam Email Classifier

This project trains and runs a simple spam-email classifier using the SMS spam dataset.

## Project Files
- dataset/spam.csv - labeled SMS/spam dataset
- main.py - trains the classifier and saves model files
- predict.py - loads the saved model and predicts whether a message is spam
- models/ - saved model artifacts

## How to Run
1. Install dependencies:
   pip install -r requirements.txt
2. Train the model:
   python main.py
3. Test prediction:
   python predict.py

## Notes
- The dataset is based on the UCI SMS Spam Collection.
- The model uses TF-IDF vectorization and a Naive Bayes classifier.
