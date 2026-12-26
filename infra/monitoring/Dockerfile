FROM python:3.12.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir \
    "prometheus-client>=0.21,<1.0" \
    "httpx>=0.27,<1.0"

RUN useradd --create-home --shell /usr/sbin/nologin --uid 10002 exporter

WORKDIR /app
COPY thor_exporter.py /app/thor_exporter.py
RUN chown -R exporter:exporter /app

USER exporter
EXPOSE 9105

CMD ["python", "/app/thor_exporter.py"]
