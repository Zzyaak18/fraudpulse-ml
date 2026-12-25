FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && useradd --create-home fp
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock
COPY fraudpulse fraudpulse
COPY sql sql
COPY artifacts artifacts
COPY web/index.html web/index.html
RUN mkdir data && chown fp data
USER fp
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=4s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3)"
CMD ["python","-m","uvicorn","fraudpulse.service:app","--host","0.0.0.0","--no-access-log"]
