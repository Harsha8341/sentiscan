from flask import Flask, render_template, request, jsonify
from textblob import TextBlob
import nltk
from collections import Counter
import re

app = Flask(__name__)

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

from nltk.corpus import stopwords

def get_sentiment_label(polarity):
    if polarity >= 0.5:
        return "Very Positive", "#22c55e"
    elif polarity >= 0.1:
        return "Positive", "#86efac"
    elif polarity <= -0.5:
        return "Very Negative", "#ef4444"
    elif polarity <= -0.1:
        return "Negative", "#fca5a5"
    else:
        return "Neutral", "#94a3b8"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'Please enter some text to analyze.'})

    blob = TextBlob(text)

    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    sentiment_label, sentiment_color = get_sentiment_label(polarity)

    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    sentences = list(blob.sentences)

    stop_words = set(stopwords.words('english'))
    keywords = [w for w in words if w not in stop_words and len(w) > 2]
    top_keywords = Counter(keywords).most_common(6)

    avg_sentence_length = round(len(words) / max(len(sentences), 1), 1)

    return jsonify({
        'sentiment': sentiment_label,
        'sentiment_color': sentiment_color,
        'polarity': round(polarity, 3),
        'subjectivity': round(subjectivity, 3),
        'word_count': len(words),
        'sentence_count': len(sentences),
        'char_count': len(text),
        'avg_sentence_length': avg_sentence_length,
        'top_keywords': [{'word': w, 'count': c} for w, c in top_keywords],
        'polarity_percent': round((polarity + 1) / 2 * 100, 1),
        'subjectivity_percent': round(subjectivity * 100, 1)
    })

if __name__ == '__main__':
    app.run(debug=True)