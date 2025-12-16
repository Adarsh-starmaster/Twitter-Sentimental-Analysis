# Twitter-Sentimental-Analysis
TweetFeels is a modular machine learning project that performs sentiment and emotion analysis on tweets scraped from X (Twitter). It uniquely predicts emotion type along with confidence percentages, making results more interpretable and insightful.
# README.md
# ================================================
# Welcome to TweetFeels: A Modular ML Project for Sentiment & Emotion Analysis! 😊

## What's This?
A beginner-friendly pipeline to scrape tweets from X (formerly Twitter), train simple ML models for sentiment (positive/negative/neutral) and emotion (happy/sad/angry/etc.), and predict on new data. Built modular so you can tweak parts independently—perfect for learning ML! We're using twscrape for scraping (modern, Python 3.13+ friendly, no API key needed—just a free X login).

## Setup
1. **Clone or Create the Folder Structure**:
   ```
   tweetfeels/
   ├── main.py
   ├── requirements.txt
   ├── README.md
   ├── data/
   │   └── training_data.csv  # Edit/add your labels here
   └── src/
       ├── __init__.py  # Empty file to make it a package
       ├── scraper.py
       ├── preprocessor.py
       ├── trainer.py
       └── predictor.py
   ```
   (Create `models/` folder when running—it auto-makes.)

2. **Install Dependencies**:
   ```
   pip install -r requirements.txt
   ```
   This pulls pandas, twscrape, NLTK, scikit-learn, etc. (Takes ~2-5 mins.)

3. **Set Up Twscrape (One-Time Scraping Auth)**:
   - Create a temp `accounts.txt` in the root: One line like `your_username:your_password:your_email:your_app_password` (no @, use Gmail app password for auto-verification or manual mode).
   - Run: `twscrape add_accounts accounts.txt "username:password:email:email_password"`
   - Then: `twscrape login_accounts --manual` (enter X's 6-digit email code).
   - Verify: `twscrape accounts` (look for "logged_in: True").
   - Delete `accounts.txt` after—creds are encrypted!

4. **Add Training Data**:
   Edit `data/training_data.csv` (CSV with Tweet,Sentiment,Emotion columns). Start with the samples; add thousands for better accuracy (grab from Kaggle?).

## Run It!
- **Full Pipeline**: `python main.py` (scrapes "AI", cleans, trains if needed, predicts). Outputs to terminal + `data/predicted_tweets.csv`.
- **Just Scrape**: `python src/scraper.py` (grabs 5 AI tweets by default—tweak query in code).
- **Train Only**: `python src/trainer.py` (uses training CSV, saves models to `models/`).
- **Predict on Existing CSV**: Tweak `main.py` (set `train=False`) or run `python src/predictor.py`.

## How It Works
- **Scraper** (`scraper.py`): Grabs tweets via twscrape (async, auth-based—no blocks like old tools). Outputs DataFrame with Date/Tweet.
- **Preprocessor** (`preprocessor.py`): Cleans text (removes URLs, punctuation, stopwords; lowercases). Adds "Clean_Tweet" column.
- **Trainer** (`trainer.py`): Loads labeled data, trains TF-IDF + Logistic Regression (sentiment & emotion). Evaluates & saves models with joblib.
- **Predictor** (`predictor.py`): Loads models, cleans input, predicts sentiment first (then emotion for negatives). Batch mode for DataFrames.
- **Main** (`main.py`): Runs the full flow—scrape → preprocess → train → predict. Flags to skip steps.

Example Output (from main.py):
```
🚀 Starting the Tweet Emotion ML Adventure!

1. 🕵️‍♂️ Scraping...
✅ Grabbed 100 tweets—let's analyze those feels!

2. 🧼 Cleaning...
🧼 Preprocessed 100 tweets into 'Clean_Tweet' column.

3. 🧠 Training...
📚 Loaded 10 training examples.
🌤️ Sentiment Report:
              precision    recall  f1-score   support
     Negative       1.00      1.00      1.00         2
      Neutral       0.00      0.00      0.00         0
     Positive       0.50      1.00      0.67         1
    accuracy                           0.75         3
   macro avg       0.50      0.67      0.56         3
weighted avg       0.75      0.75      0.75         3

😊 Emotion Report: [similar table]
💾 Models saved! Ready for predictions.

4. 🔮 Predicting...
🔮 Models loaded – crystal ball is clear!
🔍 Predicted on 100 tweets!
💾 Predictions saved to data/predicted_tweets.csv

Sample predictions:
                                                Tweet Sentiment     Emotion
0  AI is revolutionizing healthcare! Can't wait...  Positive  Happy/Excited/Grateful
1  This AI bug is driving me insane 😡 #fail      Negative       Angry
...

🎉 Pipeline complete! Check data/ for outputs.
```

## Tips to Level Up
- **More Data**: Scrape thousands (up `max_tweets` in main.py), label with LabelStudio or Prodigy.
- **Better Models**: Swap Logistic for BERT (add `transformers` to reqs, tweak trainer.py).
- **Twscrape Tweaks**: Add multiple accounts to rotate (`twscrape add_accounts` more lines). Queries: "AI lang:en filter:images".
- **Deploy**: Wrap predictor in Flask/Streamlit for a web app (analyze live tweets!).
- **Eval**: Add cross-val or confusion matrices in trainer.py (use sklearn's extras).

## Troubleshooting
- **Twscrape Login Fails?** Check email for X code; use `--manual`. Add accounts for limits.
- **No Tweets?** X blocks—try "python lang:en" or wait 24h.
- **Python Errors?** Ensure 3.10+; `pip install -r requirements.txt` again.
- **Windows/OneDrive?** Move project off OneDrive if sync glitches files.

Questions? Tweak and experiment—ML is all about iteration! 🚀 Star/fork if it helps!
