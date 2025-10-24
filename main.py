import os
import asyncio
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from data.data import TMDBMovieFetcher
from model.model import MovieRecommender

def main():
    load_dotenv()
    
    api_key = os.getenv("TMDB_API_KEY")
    if not api_key:
        print("Error: TMDB_API_KEY not found in .env file!")
        return
    
    txt_directory = "."
    fetcher = TMDBMovieFetcher(api_key)
    
    dataset_path = Path("dataset.csv")
    if dataset_path.exists():
        print("✓ dataset.csv already exists, skipping fetch.")
        movies_data = pd.read_csv(dataset_path).to_dict(orient="records")
    else:
        print("Reading movie titles from .txt files...")
        movie_titles = fetcher.read_txt_files(txt_directory)
        print(f"\nFound {len(movie_titles)} unique movie titles\n")
        
        if not movie_titles:
            print("No movie titles found in .txt files!")
            return
        
        print("Fetching movie data from TMDB API...")
        movies_data = asyncio.run(fetcher.fetch_all_movies(movie_titles))
        
        if not movies_data:
            print("No movie data was fetched!")
            return

        fetcher.save_to_csv(movies_data)
        print(f"\nDataset ready for training!")
        print(f"Total movies processed: {len(movies_data)}/{len(movie_titles)}")
    
    print("\nBuilding recommendation model...")
    recommender = MovieRecommender(catalog_path="data/movies.csv", user_path="watchlist.csv")
    recommender.fit()
    recs = recommender.recommend(top_n=3)

    print("\nTop Recommendations:\n")
    for _, row in recs.iterrows():
        reason = recommender.explain_recommendation(row, recommender.user)
        overview = str(row.get("overview", ""))[:200]
        print(f"🎬 {row['title']}")
        print(f"Why watch: {reason}")
        if overview:
            print(f"Overview: {overview}...\n") 

if __name__ == "__main__":
    main()
