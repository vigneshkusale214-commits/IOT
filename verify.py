import json, os, urllib.request, chromadb
from dotenv import load_dotenv
load_dotenv()
hdrs = {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
        "Content-Type": "application/json"}
body = json.dumps({"model": "llama-3.1-8b-instant", "max_tokens": 10,
                   "messages": [{"role": "user", "content": "Say hello in 1 word."}]}).encode()
url = "https://api.groq.com/openai/v1/chat/completions"
req = urllib.request.Request(url, data=body, headers=hdrs)
with urllib.request.urlopen(req, timeout=20) as resp:
    res = json.loads(resp.read())
print("API Connected:", res["choices"][0]["message"]["content"])
print("ChromaDB Version:", chromadb.__version__)
