import os
from dotenv import load_dotenv
from data.data import TMDBMovieFetcher
from model.model import MovieRecommender

def main():
    load_dotenv()
    
    API_KEY = os.getenv("TMDB_API_KEY")
    if not API_KEY:
        print("Error: TMDB_API_KEY not found in .env file!")
        return
    
    TXT_DIRECTORY = "."
    fetcher = TMDBMovieFetcher(API_KEY)
    
    print("Reading movie titles from .txt files...")
    movie_titles = fetcher.read_txt_files(TXT_DIRECTORY)
    print(f"\nFound {len(movie_titles)} unique movie titles\n")
    
    if not movie_titles:
        print("No movie titles found in .txt files!")
        return
    
    print("Fetching movie data from TMDB API...")
    movies_data = fetcher.fetch_all_movies(movie_titles)
    
    if movies_data:
        fetcher.save_to_csv(movies_data)
        print(f"\nDataset ready for training!")
        print(f"Total movies processed: {len(movies_data)}/{len(movie_titles)}")
        
        print("\nBuilding recommendation model...")
        recommender = MovieRecommender(catalog_path="data/movies.csv", user_path="dataset.csv")
        recommender.fit()
        recs = recommender.recommend(top_n=10)
        
        print("\nTop Recommendations:")
        print(recs.to_string(index=False))
    else:
        print("No movie data was fetched!")

if __name__ == "__main__":
    main()
