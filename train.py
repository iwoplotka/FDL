import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score

from scipy.sparse import hstack, csr_matrix

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# data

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


# Vectorizer

vectorizer_tags = CountVectorizer()
vectorizer_genres = CountVectorizer()
vectorizer_categories = CountVectorizer()

X_tags = vectorizer_tags.fit_transform(df['tag'])
X_genres = vectorizer_genres.fit_transform(df['genre'])
X_categories = vectorizer_categories.fit_transform(df['category'])
X_is_free = csr_matrix(df[['is_free']].values)

X = hstack([X_tags, X_genres, X_categories, X_is_free])
y = df['review_score'].values.astype(np.float32)

X = X.toarray().astype(np.float32)


#  split and scale

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler(with_mean=False)
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)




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


# models

class MLP_Model_1(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.net(x)


class MLP_Model_2(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.net(x)


class MLP_Model_3(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)


# training

def train_model(model, train_loader, val_loader, epochs=30):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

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

model1 = MLP_Model_1(input_dim)
model2 = MLP_Model_2(input_dim)

loss1 = train_model(model1, train_loader, val_loader)
loss2 = train_model(model2, train_loader, val_loader)


# pca

pca = PCA(n_components=300)
X_train_pca = pca.fit_transform(X_train)
X_val_pca = pca.transform(X_val)

train_loader_pca = DataLoader(GameDataset(X_train_pca, y_train), batch_size=128, shuffle=True)
val_loader_pca = DataLoader(GameDataset(X_val_pca, y_val), batch_size=128)

model3 = MLP_Model_3(300)
loss3 = train_model(model3, train_loader_pca, val_loader_pca)


# evaluate

def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X, dtype=torch.float32)).numpy()
    return (
        np.sqrt(mean_squared_error(y, preds)),
        r2_score(y, preds)
    )


rmse1, r21 = evaluate(model1, X_val, y_val)
rmse2, r22 = evaluate(model2, X_val, y_val)
rmse3, r23 = evaluate(model3, X_val_pca, y_val)

print("\nWYNIKI:")
print(f"Model 1 → RMSE={rmse1:.3f}, R2={r21:.3f}")
print(f"Model 2 → RMSE={rmse2:.3f}, R2={r22:.3f}")
print(f"Model 3 (PCA) → RMSE={rmse3:.3f}, R2={r23:.3f}")


# graphs

plt.figure(figsize=(10, 6))
plt.plot(loss1[1], label='Model 1')
plt.plot(loss2[1], label='Model 2')
plt.plot(loss3[1], label='Model 3 (PCA)')
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.legend()
plt.title("Validation Loss")
plt.show()
