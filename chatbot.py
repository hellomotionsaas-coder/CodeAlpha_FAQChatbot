"""FAQ matching engine for CodeAlpha Task 2.

Pipeline:
  1. Preprocess text with NLTK: lowercase, tokenize, remove stopwords and
     punctuation, lemmatize.
  2. Turn every FAQ question into a TF-IDF vector (word unigrams + bigrams).
  3. For a user question, compute cosine similarity against every FAQ and
     return the best match if it is above a confidence threshold.
"""
import json
import string
from pathlib import Path

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

for pkg, path in [("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab"),
                  ("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg, quiet=True)

# Keep question words and negations: "how", "can", "not" change the meaning of a FAQ.
KEEP = {"how", "what", "when", "where", "why", "can", "not", "no"}
STOPWORDS = set(stopwords.words("english")) - KEEP
LEMMATIZER = WordNetLemmatizer()


def preprocess(text: str) -> str:
    tokens = word_tokenize(text.lower())
    cleaned = [
        LEMMATIZER.lemmatize(LEMMATIZER.lemmatize(tok), pos="v")
        for tok in tokens
        if tok not in STOPWORDS and tok not in string.punctuation and tok.isalnum()
    ]
    return " ".join(cleaned)


GREETINGS = {"hi", "hello", "hey", "hii", "namaste", "good morning", "good evening"}
THANKS = {"thanks", "thank you", "thx", "ty", "ok thanks", "great thanks"}


class FAQChatbot:
    def __init__(self, faq_path: str | Path, threshold: float = 0.25):
        data = json.loads(Path(faq_path).read_text(encoding="utf-8"))
        self.topic = data["topic"]
        self.faqs = data["faqs"]
        self.threshold = threshold
        # Intent matching: every FAQ is represented by its question plus several
        # alternate phrasings ("patterns"). Each phrasing becomes one document.
        docs, self.owner = [], []
        for i, f in enumerate(self.faqs):
            for phrase in [f["question"], *f.get("patterns", [])]:
                docs.append(preprocess(phrase))
                self.owner.append(i)
        self.owner = np.array(self.owner)
        # Two views of the text: whole words (meaning) and character n-grams
        # (robust to typos like "refnd" or "delivary").
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.word_matrix = self.word_vec.fit_transform(docs)
        self.char_matrix = self.char_vec.fit_transform(docs)

    def top_matches(self, question: str, k: int = 3):
        q = preprocess(question)
        word_scores = cosine_similarity(self.word_vec.transform([q]), self.word_matrix)[0]
        char_scores = cosine_similarity(self.char_vec.transform([q]), self.char_matrix)[0]
        scores = 0.6 * word_scores + 0.4 * char_scores
        # An FAQ's score is the best score among all of its phrasings.
        faq_scores = np.zeros(len(self.faqs))
        np.maximum.at(faq_scores, self.owner, scores)
        best = faq_scores.argsort()[::-1][:k]
        return [(self.faqs[i], float(faq_scores[i])) for i in best]

    def reply(self, question: str) -> dict:
        q = question.strip().lower().strip(string.punctuation + " ")
        if q in GREETINGS:
            return {"answer": "Hi! 👋 Ask me anything about orders, delivery, payments, returns or warranty.",
                    "score": 1.0, "matched": None, "suggestions": []}
        if q in THANKS:
            return {"answer": "You're welcome! Anything else I can help with?",
                    "score": 1.0, "matched": None, "suggestions": []}

        matches = self.top_matches(question)
        best_faq, best_score = matches[0]
        if best_score >= self.threshold:
            return {"answer": best_faq["answer"], "score": best_score,
                    "matched": best_faq["question"],
                    "suggestions": [f["question"] for f, s in matches[1:] if s > 0.1]}
        return {
            "answer": "Sorry, I couldn't find an answer to that. Try rephrasing, "
                      "or pick one of the related questions below.",
            "score": best_score, "matched": None,
            "suggestions": [f["question"] for f, s in matches if s > 0.05],
        }


if __name__ == "__main__":
    bot = FAQChatbot(Path(__file__).with_name("faqs.json"))
    print(f"FAQ bot for {bot.topic}. Type 'quit' to exit.")
    while (q := input("You: ")).lower() not in {"quit", "exit"}:
        r = bot.reply(q)
        print(f"Bot ({r['score']:.2f}): {r['answer']}")
