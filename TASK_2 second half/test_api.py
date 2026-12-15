from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

response = client.get("/health")
assert response.status_code == 200
assert response.json()["status"] == "ok"
print("Health test passed")

response = client.post("/predict", json={"text": "charged twice, urgent please resolve"})
assert response.status_code == 200
assert response.json()["category"] == "Billing"
assert response.json()["priority"] == "High"
assert 0 <= response.json()["confidence"] <= 1
print("Prediction test passed")
print(response.json())

response = client.post("/predict", json={"text": ""})
assert response.status_code == 422
print("Empty text test passed")

response = client.post("/predict", json={})
assert response.status_code == 422
print("Missing text test passed")

response = client.post("/predict-batch", json=[
    {"text": "charged twice"},
    {"text": "forgot password"}
])
assert response.status_code == 200
assert len(response.json()) == 2
print("Batch prediction test passed")

print("All 5 tests passed")
