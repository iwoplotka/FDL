import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from scipy.sparse import hstack, csr_matrix

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


#data

df_games = pd.read_csv('games.csv', usecols=['app_id', 'is_free'], dtype={'app_id': str})
df_tags = pd.read_csv('tags.csv', usecols=['app_id', 'tag'], dtype={'app_id': str})
df_reviews = pd.read_csv('reviews.csv', usecols=['app_id', 'review_score'], dtype={'app_id': str})
df_genres = pd.read_csv('genres.csv', usecols=['app_id', 'genre'], dtype={'app_id': str})
df_categories = pd.read_csv('categories.csv', usecols=['app_id', 'category'], dtype={'app_id': str})

for df_col, col in [(df_tags, 'tag'), (df_genres, 'genre'), (df_categories, 'category')]:
    df_col[col] = df_col[col].fillna("").apply(lambda x: x.replace(" ", "_"))

tags_grouped = df_tags.groupby('app_id')['tag'].apply(lambda x: ' '.join(x)).reset_index()
genres_grouped = df_genres.groupby('app_id')['genre'].apply(lambda x: ' '.join(x)).reset_index()
categories_grouped = df_categories.groupby('app_id')['category'].apply(lambda x: ' '.join(x)).reset_index()

df = df_games.merge(tags_grouped, on='app_id', how='left')
df = df.merge(genres_grouped, on='app_id', how='left')
df = df.merge(categories_grouped, on='app_id', how='left')
df = df.merge(df_reviews, on='app_id', how='left')

df = df.fillna("")
df['review_score'] = pd.to_numeric(df['review_score'], errors='coerce')
df = df.dropna(subset=['review_score'])
df = df[df['review_score'] != 0]

if df['is_free'].dtype == 'object':
    df['is_free'] = df['is_free'].map({'True': 1, 'False': 0})
else:
    df['is_free'] = df['is_free'].astype(int)



# binary

THRESHOLD = 6.0
y = (df['review_score'].values >= THRESHOLD).astype(np.float32)


# vectorization
vectorizer_tags = CountVectorizer()
vectorizer_genres = CountVectorizer()
vectorizer_categories = CountVectorizer()

X_tags = vectorizer_tags.fit_transform(df['tag'])
X_genres = vectorizer_genres.fit_transform(df['genre'])
X_categories = vectorizer_categories.fit_transform(df['category'])
X_is_free = csr_matrix(df[['is_free']].values)

X = hstack([X_tags, X_genres, X_categories, X_is_free])
X = X.toarray().astype(np.float32)


#split and scale

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler(with_mean=False)
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

X_train = np.nan_to_num(X_train)
X_val = np.nan_to_num(X_val)




class GameDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


train_loader = DataLoader(GameDataset(X_train, y_train), batch_size=128, shuffle=True)
val_loader = DataLoader(GameDataset(X_val, y_val), batch_size=128)


# model

class BinaryClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# training

def train_model(model, train_loader, val_loader, epochs=20):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCELoss()

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                val_loss += criterion(model(Xb), yb).item()

        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        print(f"Epoch {epoch+1}: Train={train_loss:.4f}, Val={val_loss:.4f}")

    return train_losses, val_losses


input_dim = X_train.shape[1]
model = BinaryClassifier(input_dim)

losses = train_model(model, train_loader, val_loader)


# ev

model.eval()
with torch.no_grad():
    y_pred_prob = model(torch.tensor(X_val, dtype=torch.float32)).numpy()
    y_pred = (y_pred_prob >= 0.5).astype(int)

acc = accuracy_score(y_val, y_pred)
cm = confusion_matrix(y_val, y_pred)
precision = precision_score(y_val, y_pred)
recall = recall_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred)

print("\nMETRYKI:")
print("Accuracy:", acc)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print("\nConfusion Matrix:\n", cm)


#confusion matrix

plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
plt.show()
