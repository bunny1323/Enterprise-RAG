import requests

r = requests.post(
    "http://127.0.0.1:8000/api/v1/chat",
    json={"query": "How should the information about service limit definition be used when checking performance test results?"},
    timeout=60,
)
print("Status code:", r.status_code)
data = r.json()
print("Answer:", data.get("answer", "")[:300])
print("Citations count:", len(data.get("citations", [])))
for c in data.get("citations", [])[:3]:
    print(" -", c.get("file_name"), "page:", c.get("page_number"), "printed_page:", c.get("printed_page_number"))
