FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt
COPY app_dashboard_salud-v2.py insurance.csv ./
RUN useradd --create-home appuser
USER appuser
EXPOSE 8501
CMD ["streamlit", "run", "app_dashboard_salud-v2.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
