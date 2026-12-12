# CodeAlpha – FAQ Chatbot

Task 2 of the CodeAlpha Artificial Intelligence internship.

A chatbot that answers customer questions for a sample online electronics store, "ShopEase". It finds the stored FAQ closest to what the user typed and replies with that FAQ's answer.

## How it works
1. **FAQ data** (`faqs.json`): 26 FAQs. Each has a question, an answer and several alternate phrasings ("patterns") that a customer might type instead.
2. **Preprocessing with NLTK**: lowercase → tokenize → remove stopwords and punctuation → lemmatize. Question words like *how* and *can*, and negations like *not*, are kept because they change the meaning.
3. **Vectorizing**: every phrasing is turned into two TF-IDF vectors:
   - word unigrams and bigrams, which capture meaning
   - character 3–5-grams, which tolerate typos such as "delivary" or "refnd"
4. **Matching**: the user's question is compared with every phrasing using **cosine similarity** (60% word score + 40% character score). An FAQ's score is the best score among its phrasings.
5. **Response**: if the best score is above the confidence threshold, the bot shows that answer. If not, it says it doesn't know and suggests related questions. Greetings and thanks get their own replies.

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py      # chat UI in the browser
python chatbot.py         # simple terminal version
```
The sidebar lets you adjust the confidence threshold and shows which FAQ matched and its similarity score.

## Customise
To use the bot for a different product, edit `faqs.json` and add your own questions, answers and patterns.

## Tech
Python · NLTK · scikit-learn (TF-IDF, cosine similarity) · Streamlit
