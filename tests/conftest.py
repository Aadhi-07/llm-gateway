import os

# Set deterministic test env vars before app.config is imported so unit tests
# never depend on a real .env file or leak real credentials.
if not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = "test-dummy-gemini-key"
os.environ["GATEWAY_API_KEY"] = ""
