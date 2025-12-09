import pandas as pd
import numpy as np
import ollama
import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any

class MovieRecommender:
    def __init__(self, catalog_path="data/movies.csv", watchlist_path="watchlist.csv", history_path="history.json", model_name="llama3.2:latest"):
        self.catalog_path = catalog_path
        self.watchlist_path = watchlist_path
        self.history_path = history_path
        self.model_name = model_name
        self.catalog = None
        self.watchlist = None
        self.history = set()
        self.tfidf_matrix = None
        self.vectorizer = None
        
        self.load_data()
        self.prepare_retrieval()

    def load_data(self):
        if os.path.exists(self.catalog_path):
            self.catalog = pd.read_csv(self.catalog_path)
            for col in ["genres", "keywords", "cast", "director", "overview", "tagline"]:
                if col in self.catalog.columns:
                    self.catalog[col] = self.catalog[col].fillna("")
        else:
            print(f"Warning: Catalog file not found at {self.catalog_path}")
            print("Please ensure data/movies.csv exists or recommendations will be limited.")
            self.catalog = pd.DataFrame()

        if os.path.exists(self.watchlist_path):
            self.watchlist = pd.read_csv(self.watchlist_path)
            if self.watchlist.empty:
                print("Warning: Watchlist is empty. Add movies to watchlist.txt to get personalized recommendations.")
        else:
            print("Warning: Watchlist file not found. Creating empty watchlist.")
            self.watchlist = pd.DataFrame(columns=["title"])

        if os.path.exists(self.history_path):
            try:
                with open(self.history_path, "r") as f:
                    self.history = set(json.load(f))
            except Exception as e:
                print(f"Warning: Failed to load history from {self.history_path}: {e}")
                self.history = set()
        else:
            self.history = set()

    def prepare_retrieval(self):
        if self.catalog.empty:
            return

        self.catalog["soup"] = (
            self.catalog["genres"] + " " + 
            self.catalog["keywords"] + " " + 
            self.catalog["cast"] + " " + 
            self.catalog["director"] + " " + 
            self.catalog["overview"]
        )
        
        self.vectorizer = TfidfVectorizer(stop_words="english", min_df=2)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.catalog["soup"])

    def get_candidates(self, top_k=20) -> pd.DataFrame:
        if self.catalog.empty:
            print("Error: Cannot generate recommendations without a movie catalog.")
            return pd.DataFrame()
            
        if self.watchlist.empty:
            if "popularity" in self.catalog.columns:
                return self.catalog.sort_values("popularity", ascending=False).head(top_k)
            return self.catalog.head(top_k)

        user_indices = []
        not_found = []
        for title in self.watchlist["title"]:
            matches = self.catalog[self.catalog["title"] == title].index
            if not matches.empty:
                user_indices.append(matches[0])
            else:
                not_found.append(title)
        
        if not_found:
            print(f"Warning: {len(not_found)} movie(s) from watchlist not found in catalog: {not_found[:3]}..." if len(not_found) > 3 else f"Warning: Movies not found in catalog: {not_found}")
        
        if not user_indices:
            print("Warning: No watchlist movies matched catalog. Using popular movies.")
            if "popularity" in self.catalog.columns:
                return self.catalog.sort_values("popularity", ascending=False).head(top_k)
            return self.catalog.head(top_k)

        user_profile = np.asarray(self.tfidf_matrix[user_indices].mean(axis=0))
        
        cosine_sim = cosine_similarity(user_profile, self.tfidf_matrix)
        
        sim_scores = list(enumerate(cosine_sim[0]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        watched_titles = set(self.watchlist["title"].tolist())
        excluded_titles = watched_titles.union(self.history)
            
        candidates_indices = []
        for i, score in sim_scores:
            title = self.catalog.iloc[i]["title"]
            if title not in excluded_titles:
                candidates_indices.append(i)
                if len(candidates_indices) >= top_k:
                    break
                    
        return self.catalog.iloc[candidates_indices]

    def update_history(self, new_recommendations: List[str]):
        self.history.update(new_recommendations)
        try:
            with open(self.history_path, "w") as f:
                json.dump(list(self.history), f)
        except Exception as e:
            print(f"Warning: Failed to save recommendation history: {e}")

    def recommend(self) -> str:
        candidates = self.get_candidates(top_k=15)
        
        if candidates.empty:
            return "Error: No candidates available for recommendation. Please check catalog and watchlist."
        
        liked_movies = self.watchlist["title"].tolist()

        candidates_str = ""
        candidate_titles = set()
        for _, row in candidates.iterrows():
            title = row['title']
            candidate_titles.add(title)
            overview = str(row['overview'])[:100] if pd.notna(row['overview']) else "No overview available"
            genres = str(row['genres']) if pd.notna(row['genres']) else "Unknown"
            candidates_str += f"- {title} (Genres: {genres}, Overview: {overview}...)\n"

        prompt = f"""
        You are a movie recommendation expert. 
        The user has watched and liked these movies: {', '.join(liked_movies[:10])}.
        
        Here is a list of candidate movies that are similar to the user's taste:
        {candidates_str}
        
        Task:
        1. Select exactly 5 movies from the candidate list above to recommend.
        2. One of them must be a "Strong Recommendation" based on the user's history.
        3. Assign a rating (1-10) to each movie based on how well it fits the user's taste.
        4. Explain briefly why you chose each one.
        
        Format your response as a JSON object with this structure:
        {{
            "recommendations": [
                {{
                    "title": "Movie Title",
                    "reason": "Why you recommended it",
                    "is_strong_recommendation": true/false,
                    "rating": 8.5
                }}
            ]
        }}
        Only return the JSON object, no other text.
        """
        
        try:
            response = ollama.chat(model=self.model_name, messages=[
                {'role': 'system', 'content': 'You are a helpful movie recommender that outputs JSON.'},
                {'role': 'user', 'content': prompt},
            ])
            result = response['message']['content']
            
            try:
                if "```json" in result:
                    result_clean = result.split("```json")[1].split("```")[0].strip()
                elif "```" in result:
                    result_clean = result.split("```")[1].split("```")[0].strip()
                else:
                    result_clean = result
                    
                data = json.loads(result_clean)
                recommendations = data.get("recommendations", [])
                
                invalid_recs = [rec['title'] for rec in recommendations if rec.get('title') not in candidate_titles]
                if invalid_recs:
                    print(f"Warning: LLM recommended movies not in candidate list: {invalid_recs}")
            except:
                pass
            
            return result
        except Exception as e:
            return f"Error communicating with Ollama: {e}"
