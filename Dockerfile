FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py color_sign_detector.py ./
COPY templates ./templates
COPY runs/detect/road_signs_4class/weights/best.pt ./runs/detect/road_signs_4class/weights/best.pt

RUN mkdir -p /app/uploads_history && chmod -R 777 /app/uploads_history

ENV PORT=7860
ENV HOST=0.0.0.0
EXPOSE 7860

CMD ["python", "-u", "app.py"]
