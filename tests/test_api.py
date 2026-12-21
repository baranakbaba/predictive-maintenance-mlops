from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get('/health')
    assert response.status_code == 200

def test_docs_endpoint():
    response = client.get('/docs')
    assert response.status_code == 200
