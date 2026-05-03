import json, urllib.request, time
import os
API_KEY = os.environ.get("NVIDIA_API_KEY", "")
URL = "https://integrate.api.nvidia.com/v1/chat/completions"
for model in ["deepseek-ai/deepseek-v4-pro","z-ai/glm-5.1","z-ai/glm4.7","z-ai/glm5","minimaxai/minimax-m2.5","minimaxai/minimax-m2.7"]:
    body = {"model":model,"messages":[{"role":"user","content":"Say hi"}],"max_tokens":15}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Authorization":f"Bearer {API_KEY}","Content-Type":"application/json"})
    t0=time.time()
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            d=json.loads(r.read().decode())
            txt = d["choices"][0]["message"]["content"][:50]
            print(f"OK ({time.time()-t0:.1f}s) {model}: {txt}")
    except Exception as e:
        print(f"FAIL ({time.time()-t0:.1f}s) {model}: {str(e)[:50]}")
