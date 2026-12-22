ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py preprocess.py ./
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
EXPOSE 8080
ENTRYPOINT ["sh", "-c", "exec gunicorn --preload --workers 1 --bind 0.0.0.0:8080 app:app", "--"]
