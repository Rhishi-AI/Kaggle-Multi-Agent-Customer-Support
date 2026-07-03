# Use a lightweight official Python image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8001

# Set working directory
WORKDIR /app

# Install basic compiler build-essential if any dependency needs C-bindings
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv (extremely fast Python packaging tool)
RUN pip install --no-cache-dir uv

# Copy dependency configuration
COPY pyproject.toml ./

# Install project dependencies directly into system Python for Docker runtime efficiency
RUN uv pip install --system -r pyproject.toml

# Copy the rest of the application files
COPY . .

# Expose port 8001 for local or cloud environments
EXPOSE 8001

# Start FastAPI application via Uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
