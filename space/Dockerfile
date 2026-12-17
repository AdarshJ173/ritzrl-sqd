# RitzRL-SQD Space: the explorer site plus a read-only JSON API over the raw run files.
# Standard-library Python only: no Gradio, no Streamlit, no pip installs.
FROM python:3.12-slim

ARG REPO=AdarshJ173/ritzrl-sqd
ARG REF=main

RUN useradd -m -u 1000 user
WORKDIR /app

# Pull the site (docs/) and the raw results (results/*.json) from the public GitHub repo.
RUN python - <<PY
import io, tarfile, urllib.request, pathlib
url = "https://codeload.github.com/${REPO}/tar.gz/${REF}"
data = urllib.request.urlopen(url, timeout=120).read()
root = pathlib.Path("/app")
with tarfile.open(fileobj=io.BytesIO(data)) as tar:
    for m in tar.getmembers():
        parts = pathlib.PurePosixPath(m.name).parts[1:]
        if not parts or not m.isfile() or ".." in parts:
            continue
        if parts[0] == "docs":
            dest = root / "site" / pathlib.PurePosixPath(*parts[1:])
        elif parts[0] == "results" and len(parts) == 2 and parts[1].endswith(".json"):
            dest = root / "results" / parts[1]
        else:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(tar.extractfile(m).read())
print("site files:", sum(1 for _ in (root / "site").rglob("*") if _.is_file()))
print("result files:", sorted(p.name for p in (root / "results").glob("*.json")))
PY

COPY --chown=user server.py /app/server.py
RUN chown -R user /app
USER user
ENV PORT=7860 SITE_DIR=/app/site RESULTS_DIR=/app/results
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:7860/api/health',timeout=3)"
CMD ["python", "/app/server.py"]
