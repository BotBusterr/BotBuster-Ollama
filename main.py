import os
import asyncio
import json
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from data.data import TMDBMovieFetcher
from src.recommender import MovieRecommender

def update_data(api_key):
    fetcher = TMDBMovieFetcher(api_key)
    txt_directory = "."
    
    movie_titles = fetcher.read_txt_files(txt_directory)
    
    if not movie_titles:
        return

    movies_data = asyncio.run(fetcher.fetch_all_movies(movie_titles))
    
    if movies_data:
        fetcher.save_to_csv(movies_data, "watchlist.csv")

def get_recommendations(recommender):
    response_json = recommender.recommend()
    
    try:
        if "```json" in response_json:
            response_json = response_json.split("```json")[1].split("```")[0].strip()
        elif "```" in response_json:
            response_json = response_json.split("```")[1].split("```")[0].strip()
            
        data = json.loads(response_json)
        recommendations = data.get("recommendations", [])
        
        if not recommendations:
            print("No recommendations generated.")
            return

        print("\nHere are your recommendations:")
        recommended_titles = []
        for i, rec in enumerate(recommendations):
            strong_tag = "[STRONG RECOMMENDATION] " if rec.get("is_strong_recommendation") else ""
            rating = rec.get("rating", "N/A")
            print(f"🎬 {strong_tag}{rec['title']} (Rating: {rating}/10)")
            print(f"   Why: {rec['reason']}")
            print("-" * 40)
            recommended_titles.append(rec['title'])
        
        recommender.update_history(recommended_titles)

    except json.JSONDecodeError:
        print("Error parsing model response. Raw response:")
        print(response_json)
    except Exception as e:
        print(f"An error occurred: {e}")

def main():
    load_dotenv()
    api_key = os.getenv("TMDB_API_KEY")
    if not api_key:
        print("Error: TMDB_API_KEY not found in .env file!")
        return

    update_data(api_key)

    recommender = MovieRecommender(model_name="llama3.2:latest")

    get_recommendations(recommender)

if __name__ == "__main__":
    main()
