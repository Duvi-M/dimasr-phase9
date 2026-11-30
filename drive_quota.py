"""Run with the authenticated Colab KERNEL Python, not the isolated training venv."""
import json,urllib.request
import google.auth
from google.auth.transport.requests import Request
credentials,_=google.auth.default(scopes=['https://www.googleapis.com/auth/drive.metadata.readonly'])
credentials.refresh(Request())
request=urllib.request.Request('https://www.googleapis.com/drive/v3/about?fields=storageQuota',headers={'Authorization':'Bearer '+credentials.token})
with urllib.request.urlopen(request,timeout=30) as response:data=json.load(response)['storageQuota']
if 'limit' not in data:raise RuntimeError('No finite Drive quota returned; supply a quota-limited personal account')
print(json.dumps({'limit_bytes':int(data['limit']),'used_bytes':int(data['usage']),'free_bytes':int(data['limit'])-int(data['usage'])}))
