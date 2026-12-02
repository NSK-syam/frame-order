FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.2.6 pillow==11.3.0
WORKDIR /app
COPY order.py ./
CMD ["python", "/app/order.py", "/frames"]
