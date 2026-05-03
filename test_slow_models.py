import json, urllib.request
import os
KEY = os.environ.get('NVIDIA_API_KEY', '')
for model in ['deepseek-ai/deepseek-v4-pro', 'z-ai/glm-5.1']:
    req = urllib.request.Request(
        'https://integrate.api.nvidia.com/v1/chat/completions',
        data=json.dumps({'model': model, 'messages': [{'role': 'user', 'content': 'Say hi'}], 'max_tokens': 5}).encode(),
        headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'}
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode())
            reply = d['choices'][0]['message']['content'].strip()
            print(f'{model}: OK - {reply}')
    except Exception as e:
        print(f'{model}: FAIL - {e}')
