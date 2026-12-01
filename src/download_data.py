from pathlib import Path
import hashlib, json, time, urllib.request

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
RAW.mkdir(parents=True, exist_ok=True)
URL = 'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet'
OUT = RAW / 'yellow_tripdata_2023-01.parquet'

if not OUT.exists():
    print(f'Downloading complete file: {URL}')
    urllib.request.urlretrieve(URL, OUT)

digest = hashlib.sha256()
size = 0
with OUT.open('rb') as f:
    while chunk := f.read(1024 * 1024):
        digest.update(chunk); size += len(chunk)
manifest = {
    'url': URL,
    'retrieved_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'path': str(OUT.relative_to(ROOT)),
    'bytes': size,
    'sha256': digest.hexdigest(),
}
(RAW / 'manifest.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
