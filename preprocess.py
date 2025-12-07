import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

# Load filtered CSV
df = pd.read_csv("posts_with_women_target.csv")

# Create a single label per post using majority vote
def majority_vote(label_str):
    labels = [x.strip() for x in label_str.split(",")]
    return Counter(labels).most_common(1)[0][0]

df['label'] = df['all_labels'].apply(majority_vote)


# Features and labels
X = df['tokens_str']
y = df['label']

# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y)

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

