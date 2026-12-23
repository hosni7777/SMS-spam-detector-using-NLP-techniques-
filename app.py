"""SMS Spam Detector — Streamlit UI.

Uses the model saved from the notebook (spam_model.joblib).
Run:  streamlit run app.py
"""
import joblib
import numpy as np
import streamlit as st

from spam_utils import preprocess

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("spam_model.joblib")


try:
    bundle = load_model()
except FileNotFoundError:
    st.error("spam_model.joblib not found. Run the last cell of your notebook "
             "(joblib.dump) to save your model first.")
    st.stop()

vectorizer, model = bundle["vectorizer"], bundle["model"]

# Demo test messages: (group, true label, button name, text) — none are from the dataset
EXAMPLES = [
    ("Spam", "spam", "Cash award", "You have been chosen to receive a 1000 cash award. Call 09050003091 now to claim"),
    ("Spam", "spam", "Concert tickets", "FREE entry: text MUSIC to 80082 to win concert tickets this weekend! 18+ only"),
    ("Spam", "spam", "Phone upgrade", "Your mobile was selected for a free camera phone upgrade. Reply YES or call 08000930705"),
    ("Spam", "spam", "Holiday prize", "Congratulations! You won a 2 week holiday. Txt CLAIM to 87575 to get your voucher"),
    ("Ham", "ham", "Library", "Are we still studying together at the library after class?"),
    ("Ham", "ham", "Mom", "Mom asked if you can buy bread on your way home"),
    ("Ham", "ham", "Lecture room", "The lecture was moved to room 204 tomorrow at 9"),
]


def classify(text):
    clean = preprocess(text)
    vec = vectorizer.transform([clean])
    score = float(model.decision_function(vec)[0])   # >0 = spam, <0 = ham
    return int(score > 0), score, clean, vec


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Model")
    st.write(f"**{bundle.get('name', 'BoW + Linear SVM')}**")
    for k, v in bundle.get("metrics", {}).items():
        st.metric(k, f"{v:.3f}")
    st.caption("Metrics on the 20% held-out test set (1,032 messages).")
    st.divider()
    st.caption("Pipeline: preprocessing → Bag-of-Words → Linear SVM")

# ---------------- Main ----------------
st.title("📩 SMS Spam Detector")
st.write("Type or paste an SMS message and the model will classify it as **Spam** or **Ham**.")

if "msg" not in st.session_state:
    st.session_state.msg = ""

st.write("**Try a test message:**")
for group, hint in [("Spam", "should be spam"), ("Ham", "should be ham")]:
    items = [e for e in EXAMPLES if e[0] == group]
    st.caption(f"{group} — {hint}")
    cols = st.columns(len(items))
    for col, (_, _, name, text) in zip(cols, items):
        if col.button(name, key=f"ex_{name}", use_container_width=True):
            st.session_state.msg = text

message = st.text_area("Message", key="msg", height=120,
                       placeholder="e.g. WINNER!! Claim your free prize now, call 0800...")

if st.button("Check message", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        label, score, clean, vec = classify(message)
        if label == 1:
            st.error(f"🚫 **SPAM**  ·  decision score {score:+.2f}")
        else:
            st.success(f"✅ **HAM (not spam)**  ·  decision score {score:+.2f}")
        st.caption("The decision score is the distance from the SVM boundary: "
                   "positive = spam, negative = ham, larger = more confident.")

        with st.expander("See how the model processed it"):
            st.write("**1. Cleaned text (after preprocessing):**")
            st.code(clean or "(empty after cleaning)")

            st.write("**2. Words the model knows and their influence:**")
            vocab = vectorizer.get_feature_names_out()
            idx = vec.nonzero()[1]
            if len(idx) == 0:
                st.write("None of these words were in the training vocabulary.")
            else:
                weights = model.coef_[0][idx]
                order = np.argsort(-np.abs(weights))
                rows = [{"word": vocab[idx[i]],
                         "weight": round(float(weights[i]), 3),
                         "pushes toward": "spam" if weights[i] > 0 else "ham"}
                        for i in order]
                st.dataframe(rows, use_container_width=True, hide_index=True)

# ---------------- Run every test message ----------------
st.divider()
st.subheader("Run all test messages")
if st.button(f"Run all {len(EXAMPLES)} test messages", use_container_width=True):
    rows, correct = [], 0
    for group, truth, _, text in EXAMPLES:
        label, score, _, _ = classify(text)
        pred = "spam" if label else "ham"
        correct += pred == truth
        rows.append({"group": group, "message": text, "expected": truth.upper(),
                     "predicted": pred.upper(), "score": round(score, 2),
                     "result": "✅ correct" if pred == truth else "❌ wrong"})
    st.write(f"**{correct} / {len(rows)} correct**")
    st.dataframe(rows, use_container_width=True, hide_index=True)

# ---------------- Batch test ----------------
st.divider()
st.subheader("Test several messages at once")
batch = st.text_area("One message per line", height=120, key="batch")
if st.button("Check all"):
    lines = [l for l in batch.splitlines() if l.strip()]
    if lines:
        results = []
        for line in lines:
            label, score, _, _ = classify(line)
            results.append({"message": line, "prediction": "SPAM" if label else "HAM",
                            "score": round(score, 2)})
        st.dataframe(results, use_container_width=True, hide_index=True)
