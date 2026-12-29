
import os
import hashlib
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import groq

env_path = Path(__file__).resolve().parent / ".env"

print("ENV FILE:", env_path)
print("FILE EXISTS:", env_path.exists())

loaded = load_dotenv(env_path, override=True)
print("DOTENV LOADED:", loaded)

api_key = os.getenv("GROQ_API_KEY", "").strip()

print("KEY FOUND:", bool(api_key))
print("KEY LENGTH:", len(api_key))
print("STARTS WITH gsk_:", api_key.startswith("gsk_"))
print("KEY FINGERPRINT:", hashlib.sha256(
    api_key.encode()
).hexdigest()[:12])

print("GROQ SDK VERSION:", groq.__version__)

try:
    client = Groq(api_key=api_key)
    result = client.models.list()
    print("\nSUCCESS: Groq authentication works!")
    print("Models available:", len(result.data))

except Exception as e:
    print("\nAUTHENTICATION FAILED")
    print("ERROR TYPE:", type(e).__name__)
    print("ERROR:", str(e))
