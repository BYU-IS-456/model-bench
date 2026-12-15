FROM python:3.14-slim

RUN useradd --uid 10001 --no-create-home app && mkdir /data && chown app /data
WORKDIR /app
COPY collector.py index.html ./

USER app
ENV DB_PATH=/data/reports.db PORT=8000 PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"
CMD ["python", "collector.py"]
