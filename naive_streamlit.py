import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.naive_bayes import ComplementNB
from sklearn.feature_extraction.text import TfidfVectorizer # TF IDF Vectorizer --> Term Frequency-Inverse Document Frequency

# Load Data
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"  #.tsv - tab separated values 
data = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
data['label_num'] = data['label'].map({'ham': 0, 'spam': 1})

# Vectorizer
vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9)

# buy this offer now

# [buy, this, offer, now] - Unigrams
# [buy this, this offer, offer now] - Bigrams

# min_df - minimum document frequency   - xyzpromo - 
# max_df - maximum document frequency - 90% - the, is, and, to, of

X = vectorizer.fit_transform(data['message'])
y = data['label_num']

# Train Model
model = ComplementNB()
model.fit(X, y)

# Streamlit App
st.title("📩 SMS Spam Classifier App")

# Model Stats
total_messages = len(data)
ham_messages = len(data[data['label'] == 'ham'])
spam_messages = len(data[data['label'] == 'spam'])
vocab_size = len(vectorizer.vocabulary_)

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Messages", total_messages)
    st.metric("Ham Messages", f"{ham_messages} ({ham_messages/total_messages*100:.1f}%)")
    st.metric("Spam Messages", f"{spam_messages} ({spam_messages/total_messages*100:.1f}%)")

with col2:
    st.metric("Vocabulary Size", vocab_size)

# Pie Chart
st.subheader("Class Distribution")
fig, ax = plt.subplots()
ax.pie([ham_messages, spam_messages], labels=["Ham", "Spam"], autopct='%1.0f%%', colors=["#9370DB", "#90EE90"])
st.pyplot(fig)

# Prediction Section
st.subheader("Try a Message Prediction")
user_input = st.text_area("Enter your message:")

if st.button("Predict"):
    if user_input:
        user_input_vector = vectorizer.transform([user_input])
        prediction = model.predict(user_input_vector)[0]
        st.success(f"Prediction: {'Spam 🚫' if prediction == 1 else 'Ham ✅'}")
    else:
        st.warning("Please enter a message to predict.")
