# How to Run Tickerlytics - Developer Guide

## Prerequisites
- Python 3.11 (installed via Homebrew on macOS)
- Virtual environment with all dependencies

## Step-by-Step Instructions

### 1. Navigate to Project Directory
```bash
cd "/Users/diiyarajeshkumar/Desktop/Stock-Market-Prediction-Web-App-using-Machine-Learning-And-Sentiment-Analysis-master"
```

### 2. Activate Virtual Environment
```bash
source .venv311/bin/activate
```

You should see `(.venv311)` in your terminal prompt.

### 3. Start Streamlit Server
```bash
streamlit run streamlit_app.py --server.address=localhost --server.port=8507
```

### 4. Access the Application
Open your browser and go to:
```
http://localhost:8507
```

## Alternative: Run in Background (Detached Mode)

If you want to run it in the background and keep using your terminal:

```bash
nohup streamlit run streamlit_app.py --server.address=localhost --server.port=8507 > streamlit.log 2>&1 &
```

To stop it later:
```bash
pkill -f "streamlit run"
```

## Stop the Server

### Method 1: Press Ctrl+C in the terminal where Streamlit is running

### Method 2: Kill by port
```bash
lsof -ti :8507 | xargs kill -9
```

### Method 3: Kill all Streamlit processes
```bash
pkill -f "streamlit run"
```

## Troubleshooting

### Port Already in Use
If port 8507 is busy, use a different port:
```bash
streamlit run streamlit_app.py --server.address=localhost --server.port=8508
```

### Check if Server is Running
```bash
lsof -i :8507
```

### View Streamlit Logs
If running in background, check the log file:
```bash
tail -f streamlit.log
```

## Quick Start Script

Create a file `start.sh`:
```bash
#!/bin/bash
cd "/Users/diiyarajeshkumar/Desktop/Stock-Market-Prediction-Web-App-using-Machine-Learning-And-Sentiment-Analysis-master"
source .venv311/bin/activate
streamlit run streamlit_app.py --server.address=localhost --server.port=8507
```

Make it executable:
```bash
chmod +x start.sh
```

Run it:
```bash
./start.sh
```

## Development Tips

1. **Auto-reload**: Streamlit automatically reloads when you save changes to `streamlit_app.py`
2. **Clear cache**: If you see stale data, click the hamburger menu (☰) → "Clear cache"
3. **Debug mode**: Add `--logger.level=debug` for verbose logs
4. **Headless mode**: Already configured with `--server.headless=true`



