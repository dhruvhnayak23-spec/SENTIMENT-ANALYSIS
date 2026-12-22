# Sentiment Analysis (AI/ML)

Classifies financial news sentences and market posts as **positive**, **neutral** or **negative**.

## Run it
```
pip install -r requirements.txt
python train.py     # trains and saves model.joblib and outputs/
python app.py       # open http://127.0.0.1:5000
```

## Dataset
`data/data.csv`: 5,842 rows with `Sentence` and `Sentiment` columns.

- 514 sentences appeared with both `negative` and `neutral` labels. They are kept as `negative`, because sampled cases mostly report bad news. This is a judgement call and affects the scores.
- 520 duplicate rows removed, so no sentence is in both train and test.
- Final: 5,322 rows (neutral 2,610, positive 1,852, negative 860).

## Method
1. Cleaning: lowercase, remove links, replace stock tickers and numbers with placeholders.
2. Features: TF-IDF on words (1-2 grams) and characters (3-5 grams).
3. 80/20 stratified split; models compared with 5-fold cross-validation on the training part.

| Model | CV accuracy | CV macro F1 |
|---|---|---|
| Majority-class baseline | 0.490 | 0.219 |
| Naive Bayes | 0.736 | 0.676 |
| Logistic Regression | 0.790 | 0.761 |
| Linear SVM | 0.796 | 0.767 |

Logistic Regression is used: it is very close to Linear SVM and gives class probabilities for the app.

## Test results (1,065 unseen sentences)
Accuracy **81.7%**, macro F1 **0.789**.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| negative | 0.755 | 0.680 | 0.716 |
| neutral | 0.833 | 0.908 | 0.869 |
| positive | 0.818 | 0.752 | 0.784 |

## Limitations
- Trained on financial text only. General text such as product reviews is unreliable.
- Word-based features miss negation and context (e.g. "did not report a profit").

## Future work
Fine-tune a transformer such as FinBERT; add more negative examples.

## Files
`train.py` training and evaluation, `preprocess.py` text cleaning, `app.py` and `templates/` web app, `outputs/` metrics and charts.
