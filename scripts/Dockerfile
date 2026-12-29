FROM python:3.12-slim
WORKDIR /app
RUN python -m pip install --no-cache-dir mlflow==3.19.0
COPY view_results.py scripts/view_results.py
CMD ["python", "scripts/view_results.py", "--docker"]
