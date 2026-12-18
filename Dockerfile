FROM python:3.11-slim
# libgl/glib: required by OpenCV, which the OCR engine uses
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 app && mkdir -p /app/data /home/app/.cache && chown -R app:app /app /home/app
WORKDIR /app
COPY --chown=app:app requirements.txt requirements-ocr.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ocr.txt
COPY --chown=app:app app ./app
COPY --chown=app:app evaluation ./evaluation
USER app
ENV DATA_DIR=/app/data HOME=/home/app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
