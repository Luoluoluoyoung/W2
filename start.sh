#!/bin/bash

echo "=== Starting Weather Classification Service ==="

echo "Installing dependencies..."
pip install -r requirements.txt

echo "Starting Gunicorn server..."
gunicorn -c gunicorn.conf.py src.app:app