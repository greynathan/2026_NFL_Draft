FROM python:3.12-slim

WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY nfl_draft/ nfl_draft/

ENV PYTHONUNBUFFERED=1
EXPOSE 8050
