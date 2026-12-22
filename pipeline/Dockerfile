FROM python:3.12-slim
WORKDIR /app
COPY requirements-module3.txt .
RUN pip install --no-cache-dir -r requirements-module3.txt
COPY . .
ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "src.dag_prefect"]
