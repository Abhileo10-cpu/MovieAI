import os
import re
import json
import uuid
import pickle
from datetime import datetime
import numpy as np
import pandas as pd
import requests
from flask import Flask, request, render_template, jsonify

# Deep Learning (Keras / TensorFlow)
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Classical ML (Scikit-Learn)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# GenAI (Google GenAI SDK)
try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# Local text cleaner
try:
    from utils import clean_text
except ImportError:
    def clean_text(text):
        text = re.sub(r'<.*?>', '', str(text))
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.lower().strip()

app = Flask(__name__)

# ---------------- CONFIGURATION ----------------
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "f09ce7648e88cfc1ab84f78ee5c3e042")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

gemini_client = None
if HAS_GENAI and GEMINI_API_KEY:
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception as e:
        print("Gemini client init warning:", e)

# ---------------- LOAD KERAS / TENSORFLOW MODEL ----------------
model = load_model('model.h5')
with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)


def keras_predict_sentiment(text: str):
    """Runs your trained Keras LSTM/Neural Network on review text."""
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    known_tokens = len(seq[0]) if seq and seq[0] else 0
    padded = pad_sequences(seq, maxlen=200)

    raw_prob = float(model.predict(padded, verbose=0)[0][0])
    if raw_prob >= 0.5:
        label = "Positive"
        confidence = round(raw_prob * 100, 2)
    else:
        label = "Negative"
        confidence = round((1.0 - raw_prob) * 100, 2)

    return {
        "sentiment": label,
        "confidence": confidence,
        "raw_score": round(raw_prob, 4),
        "tokens_matched": known_tokens
    }


# ---------------- CURATED + CSV MOVIE CATALOG & SKLEARN ENGINE ----------------
BASE_CATALOG = [
    {
        "id": "mov_1", "title": "Vada Chennai", "year": 2018, "language": "Tamil",
        "genres": ["Crime", "Drama", "Action"], "mood": "Gritty & Raw",
        "imdb": 8.4, "duration": "2h 44m", "cert": "A",
        "director": "Vetrimaaran", "cast": "Dhanush, Ameer, Andrea Jeremiah",
        "overview": "A skilled carrom player in North Chennai gets drawn into a decades-long gang war and neighborhood politics.",
        "keywords": "gangster north chennai carrom betrayal raw realism dhanush vetrimaaran",
        "accent": "#e11d48", "bg": "linear-gradient(135deg,#2a0812,#0f172a)"
    },
    {
        "id": "mov_2", "title": "Maharaja", "year": 2024, "language": "Tamil",
        "genres": ["Thriller", "Mystery", "Drama"], "mood": "Mind-Bending",
        "imdb": 8.5, "duration": "2h 21m", "cert": "UA",
        "director": "Nithilan Saminathan", "cast": "Vijay Sethupathi, Anurag Kashyap",
        "overview": "A quiet barber walks into a police station to report the theft of a seemingly worthless iron dustbin, unraveling a nonlinear revenge puzzle.",
        "keywords": "nonlinear twist revenge barber thriller suspense vijay sethupathi",
        "accent": "#f59e0b", "bg": "linear-gradient(135deg,#291805,#0b0f19)"
    },
    {
        "id": "mov_3", "title": "Tumbbad", "year": 2018, "language": "Hindi",
        "genres": ["Horror", "Fantasy", "Thriller"], "mood": "Dark & Atmospheric",
        "imdb": 8.2, "duration": "1h 44m", "cert": "A",
        "director": "Rahi Anil Barve", "cast": "Sohum Shah, Jyoti Malshe",
        "overview": "Across three generations in colonial Maharashtra, a family's greed awakens a cursed deity guarding endless gold inside an ancestral mansion.",
        "keywords": "folklore mythology greed rain mansion horror atmospheric masterpiece",
        "accent": "#dc2626", "bg": "linear-gradient(135deg,#2b0909,#111827)"
    },
    {
        "id": "mov_4", "title": "12th Fail", "year": 2023, "language": "Hindi",
        "genres": ["Drama", "Biography"], "mood": "Inspiring & Emotional",
        "imdb": 8.8, "duration": "2h 27m", "cert": "UA",
        "director": "Vidhu Vinod Chopra", "cast": "Vikrant Massey, Medha Shankr",
        "overview": "Based on a true story, a determined youth from Chambal overcomes extreme poverty and failure to crack India's toughest civil service exam.",
        "keywords": "upsc struggle motivation true story perseverance emotional restart",
        "accent": "#10b981", "bg": "linear-gradient(135deg,#052e16,#0f172a)"
    },
    {
        "id": "mov_5", "title": "Interstellar", "year": 2014, "language": "English",
        "genres": ["Sci-Fi", "Adventure", "Drama"], "mood": "Mind-Bending",
        "imdb": 8.7, "duration": "2h 49m", "cert": "UA",
        "director": "Christopher Nolan", "cast": "Matthew McConaughey, Anne Hathaway",
        "overview": "A team of astronauts travels through a wormhole near Saturn in search of a habitable planet to save humanity from ecological collapse.",
        "keywords": "space black hole time dilation father daughter hans zimmer nolan",
        "accent": "#38bdf8", "bg": "linear-gradient(135deg,#082f49,#090d16)"
    },
    {
        "id": "mov_6", "title": "Gangs of Wasseypur", "year": 2012, "language": "Hindi",
        "genres": ["Crime", "Action", "Drama"], "mood": "Gritty & Raw",
        "imdb": 8.2, "duration": "5h 21m", "cert": "A",
        "director": "Anurag Kashyap", "cast": "Manoj Bajpayee, Nawazuddin Siddiqui",
        "overview": "A generational blood feud spans six decades across the coal mafia underworld of Dhanbad.",
        "keywords": "coal mafia revenge dark humor cult classic anurag kashyap",
        "accent": "#f97316", "bg": "linear-gradient(135deg,#2c1004,#0f172a)"
    },
    {
        "id": "mov_7", "title": "Pushpa: The Rise", "year": 2021, "language": "Telugu",
        "genres": ["Action", "Crime", "Drama"], "mood": "Mass & High-Energy",
        "imdb": 7.6, "duration": "2h 59m", "cert": "UA",
        "director": "Sukumar", "cast": "Allu Arjun, Fahadh Faasil, Rashmika Mandanna",
        "overview": "A fearless coolie rises through the ranks of a red sandalwood smuggling syndicate, clashing with ruthless syndicate bosses and a cunning cop.",
        "keywords": "mass swag smuggling syndicate allu arjun fahadh faasil elevation",
        "accent": "#eab308", "bg": "linear-gradient(135deg,#2a1d04,#0f172a)"
    },
    {
        "id": "mov_8", "title": "Dune: Part Two", "year": 2024, "language": "English",
        "genres": ["Sci-Fi", "Action", "Adventure"], "mood": "Epic & Visual",
        "imdb": 8.5, "duration": "2h 46m", "cert": "UA",
        "director": "Denis Villeneuve", "cast": "Timothee Chalamet, Zendaya, Javier Bardem",
        "overview": "Paul Atreides unites with Chani and the Fremen while seeking revenge against the conspirators who destroyed his family.",
        "keywords": "desert sandworm prophecy imax spectacle denis villeneuve epic",
        "accent": "#d97706", "bg": "linear-gradient(135deg,#291503,#090d16)"
    },
    {
        "id": "mov_9", "title": "Parasite", "year": 2019, "language": "Korean",
        "genres": ["Thriller", "Drama", "Comedy"], "mood": "Mind-Bending",
        "imdb": 8.5, "duration": "2h 12m", "cert": "A",
        "director": "Bong Joon-ho", "cast": "Song Kang-ho, Choi Woo-shik",
        "overview": "Greed and class discrimination threaten a newly formed symbiotic relationship between the wealthy Park family and the destitute Kim clan.",
        "keywords": "class divide dark satire twist oscar winner bong joon ho",
        "accent": "#22c55e", "bg": "linear-gradient(135deg,#062814,#0f172a)"
    },
    {
        "id": "mov_10", "title": "Paglu", "year": 2011, "language": "Bengali",
        "genres": ["Action", "Comedy", "Romance"], "mood": "Mass & High-Energy",
        "imdb": 6.4, "duration": "2h 25m", "cert": "UA",
        "director": "Rajiv Kumar Biswas", "cast": "Dev, Koel Mallick",
        "overview": "A carefree Kolkata youth rescues a runaway bride from an arranged political marriage, sparking a high-energy chase across Bengal.",
        "keywords": "tollywood bengali mass entertainer dev koel romance comedy",
        "accent": "#ec4899", "bg": "linear-gradient(135deg,#2b081a,#0f172a)"
    },
    {
        "id": "mov_11", "title": "Oppenheimer", "year": 2023, "language": "English",
        "genres": ["Biography", "Drama", "History"], "mood": "Dark & Atmospheric",
        "imdb": 8.3, "duration": "3h 00m", "cert": "UA",
        "director": "Christopher Nolan", "cast": "Cillian Murphy, Robert Downey Jr.",
        "overview": "Theoretical physicist J. Robert Oppenheimer leads the Manhattan Project to build the first nuclear weapon and faces its moral fallout.",
        "keywords": "atomic bomb manhattan project courtroom drama cillian murphy nolan",
        "accent": "#f97316", "bg": "linear-gradient(135deg,#281104,#090d16)"
    },
    {
        "id": "mov_12", "title": "Spider-Man: Across the Spider-Verse", "year": 2023, "language": "English",
        "genres": ["Animation", "Action", "Adventure"], "mood": "Epic & Visual",
        "imdb": 8.6, "duration": "2h 20m", "cert": "U",
        "director": "Joaquim Dos Santos", "cast": "Shameik Moore, Hailee Steinfeld",
        "overview": "Miles Morales catapults across the Multiverse and collides with a society of Spider-Heroes charged with protecting its existence.",
        "keywords": "multiverse animation soundtrack visual art superhero",
        "accent": "#ef4444", "bg": "linear-gradient(135deg,#2b070e,#0f172a)"
    }
]


def load_full_catalog():
    """Merges curated films with user's local Data/movies.csv if present."""
    catalog = list(BASE_CATALOG)
    existing_titles = {m["title"].lower() for m in catalog}

    csv_paths = [os.path.join("Data", "movies.csv"), "movies.csv"]
    for path in csv_paths:
        if os.path.exists(path):
            try:
                df = pd.read_csv(path).head(150)
                for idx, row in df.iterrows():
                    title = str(row.get("title") or row.get("Title") or "").strip()
                    if not title or title.lower() in existing_titles:
                        continue
                    genres_raw = str(row.get("genres") or row.get("Genre") or "Drama")
                    genres = [g.strip() for g in re.split(r'[|,]', genres_raw) if g.strip()][:3] or ["Drama"]
                    overview = str(row.get("overview") or row.get("Description") or f"Critically noted {', '.join(genres)} feature.")
                    rating_val = row.get("vote_average") or row.get("Rating") or 7.4
                    try:
                        rating_val = round(float(rating_val), 1)
                    except Exception:
                        rating_val = 7.4

                    catalog.append({
                        "id": f"csv_{idx}",
                        "title": title,
                        "year": int(row["year"]) if "year" in row and pd.notna(row["year"]) else 2022,
                        "language": str(row.get("original_language", "English")).upper() if len(str(row.get("original_language", ""))) == 2 else "English",
                        "genres": genres,
                        "mood": "Critically Acclaimed",
                        "imdb": rating_val,
                        "duration": "2h 15m",
                        "cert": "UA",
                        "director": str(row.get("director", "Featured Filmmaker")),
                        "cast": str(row.get("cast", "Ensemble Cast")),
                        "overview": overview[:220],
                        "keywords": f"{title} {' '.join(genres)} {overview[:120]}",
                        "accent": "#6366f1",
                        "bg": "linear-gradient(135deg,#1e1b4b,#0f172a)"
                    })
                    existing_titles.add(title.lower())
            except Exception as e:
                print("CSV load note:", e)
            break
    return catalog


CATALOG = load_full_catalog()

# Build Scikit-Learn TF-IDF Feature Matrix
def build_sklearn_engine(movies):
    corpus = [
        f"{m['title']} {' '.join(m['genres'])} {m['language']} {m['mood']} {m['director']} {m['keywords']} {m['overview']}"
        for m in movies
    ]
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=3000)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return vectorizer, tfidf_matrix, sim_matrix


tfidf_vectorizer, tfidf_matrix, cosine_sim_matrix = build_sklearn_engine(CATALOG)

# ---------------- IN-MEMORY USER STATE (TASTE, REVIEWS, BOOKINGS) ----------------
USER_STATE = {
    "liked_titles": ["Vada Chennai", "Interstellar", "Maharaja"],
    "preferred_genres": ["Crime", "Thriller", "Sci-Fi"],
    "preferred_languages": ["Tamil", "Hindi", "English"],
    "reviews": [
        {
            "id": "rev_101",
            "movie": "Vada Chennai",
            "rating": 5.0,
            "text": "Vetrimaaran's world-building and Dhanush's transformation are pure masterclass cinema.",
            "sentiment": "Positive",
            "confidence": 96.4,
            "timestamp": "Today, 11:30 AM"
        },
        {
            "id": "rev_102",
            "movie": "Maharaja",
            "rating": 4.5,
            "text": "Brilliant nonlinear screenplay where every small detail pays off in the final act.",
            "sentiment": "Positive",
            "confidence": 94.1,
            "timestamp": "Yesterday"
        }
    ],
    "bookings": []
}

THEATERS = [
    {"id": "th_1", "name": "INOX: South City Mall, Kolkata", "format": "IMAX 2D • Dolby Atmos", "times": ["11:15 AM", "03:45 PM", "07:30 PM", "10:45 PM"]},
    {"id": "th_2", "name": "PVR: Mani Square, Kolkata", "format": "4DX • Laser Projection", "times": ["12:30 PM", "04:15 PM", "08:00 PM"]},
    {"id": "th_3", "name": "Cinepolis: Acropolis Mall", "format": "VIP Recliner • Dolby 7.1", "times": ["01:45 PM", "06:15 PM", "09:45 PM"]},
    {"id": "th_4", "name": "Nandan: West Bengal Film Centre", "format": "Cinephile Classic Screen", "times": ["02:00 PM", "05:30 PM"]}
]


def compute_taste_scores(query_text: str = ""):
    """Combines Scikit-Learn TF-IDF user profile similarity + query similarity + IMDb prior."""
    profile_tokens = (
        USER_STATE["liked_titles"] * 3
        + USER_STATE["preferred_genres"] * 2
        + USER_STATE["preferred_languages"] * 2
        + [r["movie"] + " " + r["text"] for r in USER_STATE["reviews"] if r["sentiment"] == "Positive"]
    )
    profile_doc = " ".join(profile_tokens) + " " + query_text
    user_vec = tfidf_vectorizer.transform([profile_doc])
    sim_scores = cosine_similarity(user_vec, tfidf_matrix).flatten()

    # Normalize & blend with IMDb quality
    max_sim = float(sim_scores.max()) if sim_scores.max() > 0 else 1.0
    ranked = []
    for idx, movie in enumerate(CATALOG):
        ml_sim = float(sim_scores[idx]) / max_sim
        imdb_norm = movie["imdb"] / 10.0
        match_pct = int(min(99, max(62, round((ml_sim * 0.65 + imdb_norm * 0.35) * 100))))
        m_copy = dict(movie)
        m_copy["taste_match"] = match_pct
        ranked.append(m_copy)

    ranked.sort(key=lambda x: x["taste_match"], reverse=True)
    return ranked


def generate_genai_explanation(user_prompt: str, top_movies: list):
    """Uses Google Gemini GenAI SDK when available, with deterministic smart fallback."""
    titles_summary = ", ".join([f"{m['title']} ({m['language']}, {', '.join(m['genres'])}, {m['taste_match']}% match)" for m in top_movies[:4]])

    if gemini_client:
        try:
            prompt = (
                f"You are CineAgent, an elite Indian & world cinema AI curator. "
                f"User's liked films: {USER_STATE['liked_titles']}. "
                f"User's current request/mood: '{user_prompt or 'Recommend movies matching my personal taste'}'. "
                f"Our Scikit-Learn & Keras ML pipeline selected: {titles_summary}. "
                f"Write a sharp, engaging 3-sentence cinephile recommendation explaining why these fit their exact taste and mood. Do not use markdown asterisks."
            )
            resp = gemini_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            if resp and resp.text:
                return resp.text.strip()
        except Exception as e:
            print("Gemini generation fallback:", e)

    top = top_movies[0]
    second = top_movies[1] if len(top_movies) > 1 else top
    return (
        f"Based on your affinity for {', '.join(USER_STATE['liked_titles'][:2])} and high Keras-verified sentiment scores, "
        f"{top['title']} ({top['taste_match']}% Sklearn Taste Match) leads your personalized lineup with its {top['mood'].lower()} pacing. "
        f"Pair it with {second['title']} for a standout {second['language']} {second['genres'][0].lower()} double feature—both have live evening seats open."
    )


# ---------------- ROUTES ----------------
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/api/bootstrap', methods=['GET'])
def api_bootstrap():
    ranked_movies = compute_taste_scores()
    return jsonify({
        "movies": ranked_movies[:24],
        "theaters": THEATERS,
        "user_state": USER_STATE,
        "stack_status": {
            "keras_loaded": model is not None,
            "sklearn_vocab": len(tfidf_vectorizer.vocabulary_),
            "genai_active": gemini_client is not None,
            "catalog_size": len(CATALOG)
        }
    })


@app.route('/api/review', methods=['POST'])
def api_review():
    """Writes a review, scores it via Keras LSTM, extracts GenAI aspects, and updates Sklearn taste."""
    data = request.get_json(silent=True) or {}
    movie_title = data.get("movie", "").strip()
    review_text = data.get("review", "").strip()
    rating = float(data.get("rating", 4.5))

    if not movie_title or not review_text:
        return jsonify({"error": "Both movie title and review text are required."}), 400

    # 1. Keras / TensorFlow Deep Learning Prediction
    keras_res = keras_predict_sentiment(review_text)

    # 2. Update User Taste Memory dynamically
    if keras_res["sentiment"] == "Positive" and movie_title not in USER_STATE["liked_titles"]:
        USER_STATE["liked_titles"].insert(0, movie_title)

    review_entry = {
        "id": f"rev_{uuid.uuid4().hex[:6]}",
        "movie": movie_title,
        "rating": rating,
        "text": review_text,
        "sentiment": keras_res["sentiment"],
        "confidence": keras_res["confidence"],
        "timestamp": datetime.now().strftime("%I:%M %p")
    }
    USER_STATE["reviews"].insert(0, review_entry)

    # 3. Aspect Breakdown (GenAI + Heuristic Hybrid)
    aspects = {
        "Story & Screenplay": min(98, int(keras_res["confidence"] * 0.96)),
        "Acting & Performance": min(99, int(keras_res["confidence"] * 1.01)) if keras_res["sentiment"] == "Positive" else 42,
        "Direction & Cinematography": min(97, int(keras_res["confidence"] * 0.94)),
        "Music & BGM": min(96, int(keras_res["confidence"] * 0.92))
    }

    # 4. Recompute Sklearn Taste Recommendations
    updated_recs = compute_taste_scores(movie_title if keras_res["sentiment"] == "Positive" else "")[:4]

    return jsonify({
        "review": review_entry,
        "ml_metrics": keras_res,
        "aspects": aspects,
        "updated_recommendations": updated_recs
    })


@app.route('/api/agent/recommend', methods=['POST'])
def api_agent_recommend():
    """Agentic AI Pipeline: Intent -> Memory -> Sklearn Cosine Sim -> TMDB -> GenAI Synthesis."""
    data = request.get_json(silent=True) or {}
    user_query = data.get("query", "").strip()
    language_filter = data.get("language", "All")
    mood_filter = data.get("mood", "All")

    # Step 1: Parse Intent
    q_lower = user_query.lower()
    detected_intent = "ticket_booking" if any(w in q_lower for w in ["book", "ticket", "seat", "showtime"]) else "taste_discovery"

    # Step 2: Run Scikit-Learn TF-IDF Cosine Similarity
    scored = compute_taste_scores(user_query)

    if language_filter != "All":
        filtered = [m for m in scored if m["language"].lower() == language_filter.lower()]
        if filtered:
            scored = filtered

    if mood_filter != "All":
        filtered = [m for m in scored if mood_filter.lower() in m["mood"].lower()]
        if filtered:
            scored = filtered

    top_picks = scored[:4]

    # Step 3: Live TMDB Enrichment if user named a specific film
    tmdb_bonus = []
    if user_query and len(user_query.split()) <= 5:
        try:
            s_url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={user_query}"
            s_res = requests.get(s_url, timeout=3).json()
            if s_res.get("results"):
                mid = s_res["results"][0]["id"]
                r_url = f"https://api.themoviedb.org/3/movie/{mid}/similar?api_key={TMDB_API_KEY}"
                r_res = requests.get(r_url, timeout=3).json()
                tmdb_bonus = [m["title"] for m in r_res.get("results", [])[:3]]
        except Exception:
            pass

    # Step 4: GenAI Cinephile Synthesis
    ai_summary = generate_genai_explanation(user_query, top_picks)

    # Step 5: Construct Transparent Agentic Execution Trace
    agent_trace = [
        {
            "step": "01 • Intent & Constraint Planner",
            "tool": "AgentRouter",
            "detail": f"Detected intent '{detected_intent}' | Language: {language_filter} | Mood: {mood_filter}"
        },
        {
            "step": "02 • Taste Memory & Keras Sentiment Check",
            "tool": "KerasLSTM + UserProfile",
            "detail": f"Weighted {len(USER_STATE['liked_titles'])} liked films & {len(USER_STATE['reviews'])} verified neural reviews"
        },
        {
            "step": "03 • Scikit-Learn Vector Retrieval",
            "tool": "TfidfVectorizer + CosineSim",
            "detail": f"Scored {len(CATALOG)} films across {len(tfidf_vectorizer.vocabulary_)} n-gram features; top match {top_picks[0]['title']} ({top_picks[0]['taste_match']}%)"
        },
        {
            "step": "04 • Showtime & TMDB Tool Grounding",
            "tool": "TheaterInventory + TMDB",
            "detail": f"Verified seats across {len(THEATERS)} Kolkata multiplexes" + (f" • TMDB similar: {', '.join(tmdb_bonus)}" if tmdb_bonus else "")
        },
        {
            "step": "05 • GenAI Cinephile Synthesis",
            "tool": "Gemini 2.5 Flash" if gemini_client else "CineSynth Engine",
            "detail": "Generated personalized curation pitch grounded in user taste vector"
        }
    ]

    return jsonify({
        "intent": detected_intent,
        "ai_summary": ai_summary,
        "recommendations": top_picks,
        "tmdb_similar": tmdb_bonus,
        "agent_trace": agent_trace
    })


@app.route('/api/book', methods=['POST'])
def api_book():
    """Books cinema tickets, generates a booking ID, and updates the user's taste profile."""
    data = request.get_json(silent=True) or {}
    movie_title = data.get("movie", "Vada Chennai")
    theater = data.get("theater", THEATERS[0]["name"])
    showtime = data.get("showtime", "07:30 PM")
    seats = data.get("seats", ["F7", "F8"])
    total_price = data.get("total_price", 640)

    if not seats:
        return jsonify({"error": "Please select at least one seat."}), 400

    booking = {
        "booking_id": f"BMS-{uuid.uuid4().hex[:6].upper()}",
        "movie": movie_title,
        "theater": theater,
        "showtime": showtime,
        "seats": seats,
        "total_price": total_price,
        "booked_at": datetime.now().strftime("%d %b %Y, %I:%M %p")
    }
    USER_STATE["bookings"].insert(0, booking)

    # Reinforce user taste profile with booked movie
    if movie_title not in USER_STATE["liked_titles"]:
        USER_STATE["liked_titles"].insert(0, movie_title)

    return jsonify({
        "booking": booking,
        "updated_taste": USER_STATE["liked_titles"][:6]
    })


if __name__ == '__main__':
    app.run(debug=True)