import streamlit as st
import joblib

# ================= Load model & vectorizer =================
model = joblib.load("svm_emotion_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

emotion_map = {
    0: ("Anger", "😡"),
    1: ("Fear", "😨"),
    2: ("Joy", "😄"),
    3: ("Sadness", "😢"),
    4: ("Surprise", "😲"),
    5: ("Love", "❤️")
}

# ================= Page config =================
st.set_page_config(
    page_title="Emotion Detector",
    page_icon="🎭",
    layout="centered"
)

# ================= Dark / Light mode toggle =================
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
st.session_state.dark_mode = dark_mode

# ================= CSS Styling =================
if dark_mode:
    st.markdown("""
        <style>
            body {
                background-color: #0f172a;
                color: #e5e7eb;
            }
            .stTextArea textarea {
                background-color: #020617;
                color: #e5e7eb;
            }
            .emotion-box {
                background-color: #020617;
                color: #e5e7eb;
                padding: 22px;
                border-radius: 14px;
                text-align: center;
                font-size: 22px;
                margin-top: 22px;
                box-shadow: 0 4px 16px rgba(0,0,0,0.45);
            }
            .predict-btn button {
                background-color: #6366f1;
                color: white;
            }
        </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
        <style>
            .emotion-box {
                background-color: #f1f5f9;
                color: #0f172a;
                padding: 22px;
                border-radius: 14px;
                text-align: center;
                font-size: 22px;
                margin-top: 22px;
                box-shadow: 0 4px 16px rgba(0,0,0,0.10);
            }
        </style>
    """, unsafe_allow_html=True)

# ================= UI =================
st.title("🎭 Emotion Detection from Text")
st.caption("AI-powered emotion classifier using TF-IDF + SVM")

user_input = st.text_area(
    "✍️ Enter a sentence",
    placeholder="Example: I feel really excited about my future!"
)

if st.button("🔍 Predict Emotion", use_container_width=True):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        with st.spinner("Analyzing emotion..."):
            vect_text = vectorizer.transform([user_input])
            prediction = model.predict(vect_text)[0]

        emotion, emoji = emotion_map[prediction]

        st.markdown(
            f"""
            <div class="emotion-box">
                <h1>{emoji}</h1>
                <p><strong>Predicted Emotion</strong></p>
                <h2>{emotion}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("---")
st.caption("Built with ❤️ using NLP, TF-IDF & SVM")
