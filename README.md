# SMS Spam Detection 📩

## About
This project uses Machine Learning to classify SMS messages as Spam or Ham (Genuine).

It uses Natural Language Processing (NLP), TF-IDF Vectorization, and Multinomial Naive Bayes to detect unwanted messages.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- Joblib

## Model Workflow
1. Load the SMS dataset.
2. Separate messages and labels.
3. Convert text into numerical features using TF-IDF.
4. Train a Multinomial Naive Bayes classifier.
5. Evaluate model performance.
6. Save the trained model.
7. Predict whether a new SMS is Spam or Ham.

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 96% |
| Spam Precision | 100% |
| Spam Recall | 72% |
| Spam F1-score | 84% |

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train.py
```

Run prediction:

```bash
python predict.py
```

## Example

```text
Enter SMS message: Congratulations! You won a free iPhone!

Result: SPAM MESSAGE
```

## Project Structure

```text
SMS-Spam-Detection/
├── dataset/
├── train.py
├── predict.py
├── spam_detection.pkl
├── requirements.txt
└── README.md
```

## Future Improvements
- Improve spam recall.
- Experiment with different ML algorithms.
- Try Logistic Regression and SVM.
- Improve text preprocessing.

## Author
Sayak Bose

Machine Learning Enthusiast
