import os

# Set a dummy key before app.config is imported so unit tests never require
# a real .env file or leak real credentials.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = "sk-test-dummy-key"
