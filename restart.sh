#!/bin/bash
# Restart slopnesia MCP server by finding and killing the process

echo "Finding slopnesia server process..."

# Find the process more precisely
PID=$(ps aux | grep -E "uv.*slopnesia.*server.py" | grep -v grep | awk '{print $2}')

if [ -z "$PID" ]; then
    echo "No slopnesia server process found"
    exit 0
fi

echo "Found process: $PID"
echo "Killing process..."
kill -9 $PID

sleep 1

# Check if it's really dead
if ps -p $PID > /dev/null 2>&1; then
    echo "Failed to kill process"
    exit 1
else
    echo "✓ Server killed successfully"
    echo "Server will auto-restart on next MCP tool call"
fi
