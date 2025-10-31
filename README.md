# CinePy

CinePy is a Python-based movie recommendation system that fetches data from TMDB and generates personalized suggestions.

## Features
- Fetches detailed movie data (genres, cast, crew, keywords, etc.) from TMDB.
- Reads user-provided movie titles from `watchlist.txt`.
- Saves processed data into `watchlist.csv`.
- Builds a recommendation model using TF-IDF to suggest similar movies
- Provides explanations for why each recommendation was made.

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/n0sync/CinePy
   cd CinePy
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # On Windows
   .venv\Scripts\activate
   # On macOS/Linux
    source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up TMDB API key**
   - Create a `.env` file in the project root.
   - Add:
     ```
     TMDB_API_KEY=your_api_key_here
     ```

5. **Add your movies**
   - Open `watchlist.txt`.
   - Paste movie titles, one per line.

6. **Run the recommender**
   ```bash
   python main.py
   ```

## Workflow
- Input: `watchlist.txt`
- Output dataset: `watchlist.csv`
- Recommendations are printed in the console.

## License
This project is licensed under the Apache License 2.0.
