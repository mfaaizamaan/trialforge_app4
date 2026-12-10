FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt openpyxl pyarrow
COPY . .
# Data and outputs live in these folders; mount a volume on /app/data to keep them between restarts.
ENV PORT=8501
EXPOSE 8501
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0"]
