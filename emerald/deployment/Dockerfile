FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy model code
COPY nanogpt/ ./nanogpt/
COPY backend/  ./backend/

# Expose port
EXPOSE 8080

# Serve with gunicorn
CMD ["gunicorn", "backend.app:app", \
     "--workers", "1", \
     "--timeout", "120", \
     "--bind", "0.0.0.0:8080", \
     "--access-logfile", "-"]
