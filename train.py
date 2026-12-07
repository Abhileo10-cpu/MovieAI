import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from utils import clean_text
from model import build_model
import pickle

# Load data
df = pd.read_csv('data/IMDB Dataset.csv')

# Clean
df['review'] = df['review'].apply(clean_text)
df['sentiment'] = df['sentiment'].map({'positive':1, 'negative':0})

# Tokenize
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(df['review'])

X = tokenizer.texts_to_sequences(df['review'])
X = pad_sequences(X, maxlen=200)

y = df['sentiment']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = build_model(5000, 200)

# Train
model.fit(X_train, y_train, epochs=2, batch_size=128)

# Save model + tokenizer
model.save('model.h5')

with open('tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)