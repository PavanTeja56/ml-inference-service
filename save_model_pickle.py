import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

# Train simple model
X, y = make_classification(n_samples=500, n_features=4, n_informative=2, random_state=42)
model = LogisticRegression()
model.fit(X, y)

# Save to pickle
with open("rt_inference_service_v2/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved to rt_inference_service_v2/model.pkl")
