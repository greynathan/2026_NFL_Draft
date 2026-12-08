"""Run the web UI: python -m nfl_draft.app  (HOST/PORT env vars, default 0.0.0.0:8050)."""
import os

from nfl_draft.app.dashboard import app

if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8050")), debug=False)
