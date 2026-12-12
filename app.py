"""CodeAlpha Task 2 - FAQ Chatbot with a chat UI.

Run:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from chatbot import FAQChatbot

st.set_page_config(page_title="FAQ Chatbot", page_icon="💬")


@st.cache_resource
def load_bot():
    return FAQChatbot(Path(__file__).with_name("faqs.json"))


bot = load_bot()

st.title("💬 ShopEase FAQ Assistant")
st.caption("NLTK preprocessing + TF-IDF + cosine similarity to match your question to the closest FAQ.")

with st.sidebar:
    st.header("Settings")
    bot.threshold = st.slider("Match confidence threshold", 0.05, 0.6, 0.25, 0.05)
    show_debug = st.checkbox("Show matched FAQ and score", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
    st.header(f"Known FAQs ({len(bot.faqs)})")
    for f in bot.faqs:
        st.caption("• " + f["question"])

st.session_state.setdefault("messages", [
    {"role": "assistant", "content": "Hi! 👋 I'm the ShopEase assistant. Ask me about orders, "
                                     "delivery, payments, returns or warranty."}
])


def ask(question: str):
    st.session_state.messages.append({"role": "user", "content": question})
    r = bot.reply(question)
    st.session_state.messages.append({"role": "assistant", "content": r["answer"], "meta": r})


for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        meta = msg.get("meta")
        if meta and show_debug and meta["matched"]:
            st.caption(f"Matched FAQ: “{meta['matched']}” · similarity {meta['score']:.2f}")
        # Only the latest bot message gets clickable suggestions.
        if meta and meta["suggestions"] and i == len(st.session_state.messages) - 1:
            st.caption("Related questions:")
            for j, s in enumerate(meta["suggestions"]):
                st.button(s, key=f"sugg-{i}-{j}", on_click=ask, args=(s,))

if prompt := st.chat_input("Type your question..."):
    ask(prompt)
    st.rerun()
