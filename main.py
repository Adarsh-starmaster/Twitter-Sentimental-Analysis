# main.py
# ================================================
# The conductor: Orchestrates the whole ML pipeline.
# Run this to scrape → preprocess → train → predict.
# Customize flags for what to skip (e.g., if models exist).

import os
from src.scraper import scrape_tweets
from src.preprocessor import preprocess_dataframe
from src.trainer import load_training_data, train_models
from src.predictor import load_models, predict_on_dataframe

def main(scrape_query="AI", max_tweets=100, train=True, predict=True):
    """
    Full pipeline runner.
    
    Args:
        scrape_query (str): What to scrape.
        max_tweets (int): Limit.
        train (bool): Retrain models?
        predict (bool): Predict on scraped data?
    """
    print("🚀 Starting the Tweet Emotion ML Adventure!")
    
    # Step 1: Scrape
    print("\n1. 🕵️‍♂️ Scraping...")
    df = scrape_tweets(scrape_query, max_tweets, save_to_csv=True)
    
    # Step 2: Preprocess
    print("\n2. 🧼 Cleaning...")
    df = preprocess_dataframe(df)
    
    if train:
        # Step 3: Train (uses separate data)
        print("\n3. 🧠 Training...")
        train_df = load_training_data()
        train_models(train_df)
    
    if predict:
        # Step 4: Predict
        print("\n4. 🔮 Predicting...")
        models = load_models()
        df = predict_on_dataframe(df, models=models)
        df.to_csv("data/predicted_tweets.csv", index=False)
        print("💾 Predictions saved to data/predicted_tweets.csv")
        print("\nSample predictions:")
        print(df[["Tweet", "Sentiment", "Emotion"]].head())
    
    print("\n🎉 Pipeline complete! Check data/ for outputs.")

if __name__ == "__main__":
    main()