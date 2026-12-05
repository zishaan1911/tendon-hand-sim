"""Search Sketchfab for downloadable models.  python tools/sketchfab_search.py "query" [license]"""
import json, sys, urllib.parse, urllib.request
q = sys.argv[1]
params = {"type": "models", "q": q, "downloadable": "true", "count": 24, "sort_by": "-likeCount"}
if len(sys.argv) > 2:
    params["license"] = sys.argv[2]
url = "https://api.sketchfab.com/v3/search?" + urllib.parse.urlencode(params)
req = urllib.request.Request(url, headers={"User-Agent": "model-search/1.0"})
data = json.load(urllib.request.urlopen(req, timeout=30))
for m in data.get("results", []):
    lic = (m.get("license") or {}).get("label", "?")
    print(f"{m['uid']}  faces={m.get('faceCount', 0):>8}  likes={m.get('likeCount', 0):>5}  [{lic}]  {m['name'][:60]}  by {m['user']['username']}")
