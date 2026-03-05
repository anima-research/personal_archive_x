FROM python:3.12-slim

WORKDIR /app

# Install openssh-server for SCP access via TCP Proxy
RUN apt-get update && \
    apt-get install -y --no-install-recommends openssh-server && \
    rm -rf /var/lib/apt/lists/* && \
    sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config && \
    ssh-keygen -A

# Install dependencies from lockfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Python runtime files
COPY server.py db.py embeddings.py config.py archive_config.json ./
COPY mcp_server/ ./mcp_server/

# Web UI
COPY index.html nav.js ./
COPY timeline.html concepts.html embeddings.html models.html search.html tweet.html usage.html genesis.html ./
COPY tweet-renderer.js tweet-styles.css ./

# Small data files that can ship with the image
COPY genesis_data.json ./

# Entrypoint (starts sshd + app)
COPY entrypoint.sh ./

# Data dir for Railway volume mount
RUN mkdir -p /data

EXPOSE 8765 2223

CMD ["./entrypoint.sh"]
