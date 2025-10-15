import os
from dotenv import load_dotenv
from data.data import TMDBMovieFetcher

def main():
    load_dotenv()
    
    API_KEY = os.getenv("TMDB_API_KEY")
    if not API_KEY:
        print("Error: TMDB_API_KEY not found in .env file!")
        return
    
    TXT_DIRECTORY = "."
    OUTPUT_FILE = "dataset.json"
    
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
        fetcher.save_to_json(movies_data, OUTPUT_FILE)
        print(f"\nDataset ready for training: {OUTPUT_FILE}")
        print(f"Total movies processed: {len(movies_data)}/{len(movie_titles)}")
    else:
        print("No movie data was fetched!")


if __name__ == "__main__":
    main()