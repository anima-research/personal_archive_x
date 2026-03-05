#!/bin/bash
# Start sshd for SCP access to the volume, then run the app.
# SSH_PASSWORD env var controls the root password. If unset, sshd doesn't start.
# sshd listens on port 2222 to avoid conflicting with Railway's PORT assignment.

if [ -n "$SSH_PASSWORD" ]; then
    echo "root:$SSH_PASSWORD" | chpasswd
    mkdir -p /var/run/sshd
    SSHD_PORT="${SSHD_PORT:-2223}"
    /usr/sbin/sshd -p "$SSHD_PORT"
    echo "sshd started on port $SSHD_PORT"
fi

exec python server.py
