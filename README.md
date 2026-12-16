# MAX Solver Web

Arabic responsive web interface with FastAPI backend.

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

The runtime adapter `_ui_sync_rt.py` is required in the project root.

## Deploy

This repository includes `render.yaml` for a Render web service. Free-tier availability and sleep limits are controlled by the hosting provider.
