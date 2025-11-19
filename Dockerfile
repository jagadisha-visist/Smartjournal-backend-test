FROM python:3.11-alpine

WORKDIR /app

# Install OS-level build tools & dependencies for LangChain, FastAPI, Google GenAI
RUN apk add --no-cache \
    supervisor \
    bash \
    gcc \
    g++ \
    musl-dev \
    libffi-dev \
    openssl-dev \
    curl \
    make \
    linux-headers

# Copy only requirements first (to use Docker layer caching)
COPY requirements.txt /app/requirements.txt

# Install in the correct order (as documented in your requirements file)
RUN pip install --no-cache-dir langchain-core==0.2.38 && \
    pip install --no-cache-dir langsmith==0.1.77 && \
    pip install --no-cache-dir langchain-text-splitters==0.2.4 && \
    pip install --no-cache-dir langchain==0.2.16

# Install remaining Python dependencies
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy entire project
COPY . /app

# Add supervisor config
COPY supervisord.conf /etc/supervisor/conf.d/supervisord.conf

# Expose ports for the 3 services
EXPOSE 8003 8004 8005

# Start supervisor to run all 3 apps
CMD ["/usr/bin/supervisord", "-n"]

