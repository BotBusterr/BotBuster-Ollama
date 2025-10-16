import os
import pandas as pd
import requests
from pathlib import Path
from typing import List, Dict
import time

class TMDBMovieFetcher:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.themoviedb.org/3"
        self.headers = {
            "accept": "application/json"
        }
    
    def search_movie(self, title: str) -> Dict:
        search_url = f"{self.base_url}/search/movie"
        params = {
            "api_key": self.api_key,
            "query": title,
            "language": "en-US"
        }
        
        try:
            response = requests.get(search_url, params=params, headers=self.headers)
            response.raise_for_status()
            data = response.json()
            
            if data['results']:
                movie = data['results'][0]
                movie_id = movie['id']
                return self.get_movie_details(movie_id)
            else:
                return None
        except Exception as e:
            print(f"Error searching for '{title}': {str(e)}")
            return None
    
    def get_movie_details(self, movie_id: int) -> Dict:
        details_url = f"{self.base_url}/movie/{movie_id}"
        params = {
            "api_key": self.api_key,
            "append_to_response": "credits,keywords,videos"
        }
        
        try:
            response = requests.get(details_url, params=params, headers=self.headers)
            response.raise_for_status()
            data = response.json()
            
            formatted_data = {
                "id": data.get("id"),
                "title": data.get("title"),
                "original_title": data.get("original_title"),
                "overview": data.get("overview"),
                "release_date": data.get("release_date"),
                "runtime": data.get("runtime"),
                "vote_average": data.get("vote_average"),
                "vote_count": data.get("vote_count"),
                "popularity": data.get("popularity"),
                "genres": [g["name"] for g in data.get("genres", [])],
                "production_companies": [c["name"] for c in data.get("production_companies", [])],
                "production_countries": [c["name"] for c in data.get("production_countries", [])],
                "spoken_languages": [l["english_name"] for l in data.get("spoken_languages", [])],
                "budget": data.get("budget"),
                "revenue": data.get("revenue"),
                "tagline": data.get("tagline"),
                "status": data.get("status"),
                "director": self._get_director(data.get("credits", {})),
                "cast": self._get_cast(data.get("credits", {}), limit=10),
                "keywords": [k["name"] for k in data.get("keywords", {}).get("keywords", [])],
                "poster_path": data.get("poster_path"),
                "backdrop_path": data.get("backdrop_path")
            }
            
            return formatted_data
        except Exception as e:
            print(f"Error getting details for movie ID {movie_id}: {str(e)}")
            return None
    
    def _get_director(self, credits: Dict) -> str:
        crew = credits.get("crew", [])
        for person in crew:
            if person.get("job") == "Director":
                return person.get("name")
        return None
    
    def _get_cast(self, credits: Dict, limit: int = 10) -> List[str]:
        cast = credits.get("cast", [])
        return [actor.get("name") for actor in cast[:limit]]
    
    def read_txt_files(self, directory: str = ".") -> List[str]:
        movie_titles = []
        path = Path(directory)
        
        for txt_file in path.glob("*.txt"):
            try:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    titles = [line.strip() for line in lines if line.strip()]
                    movie_titles.extend(titles)
                    print(f"Read {len(titles)} titles from {txt_file.name}")
            except Exception as e:
                print(f"Error reading {txt_file}: {str(e)}")
        
        return list(dict.fromkeys(movie_titles))
    
    def fetch_all_movies(self, titles: List[str], delay: float = 0.25) -> List[Dict]:
        movies_data = []
        total = len(titles)
        
        for idx, title in enumerate(titles, 1):
            print(f"Fetching {idx}/{total}: {title}")
            movie_data = self.search_movie(title)
            
            if movie_data:
                movies_data.append(movie_data)
            else:
                print(f"  → No data found for '{title}'")
            
            time.sleep(delay)
        
        return movies_data
    
    def save_to_csv(self, data: List[Dict], output_file: str = "dataset.csv"):
        try:
            df = pd.DataFrame(data)
            
            df['genres'] = df['genres'].apply(lambda x: ' '.join(x) if isinstance(x, list) else '')
            df['keywords'] = df['keywords'].apply(lambda x: ' '.join(x) if isinstance(x, list) else '')
            df['cast'] = df['cast'].apply(lambda x: ' '.join(x) if isinstance(x, list) else '')
            df['production_companies'] = df['production_companies'].apply(lambda x: ' '.join(x) if isinstance(x, list) else '')
            df['production_countries'] = df['production_countries'].apply(lambda x: ' '.join(x) if isinstance(x, list) else '')
            df['spoken_languages'] = df['spoken_languages'].apply(lambda x: ' '.join(x) if isinstance(x, list) else '')
            
            df.to_csv(output_file, index=False, encoding='utf-8', quoting=1)
            print(f"\n✓ Successfully saved {len(data)} movies to {output_file}")
        except Exception as e:
            print(f"Error saving to CSV: {str(e)}")