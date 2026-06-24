"""
Crowd Flow Predictor — uses Scikit-Learn Linear Regression to extrapolate
future crowd volume from historical zone_logs data.

Fixes applied:
  1. Timestamp parsing: uses datetime.fromisoformat() to safely handle both
     "YYYY-MM-DD HH:MM:SS" and "YYYY-MM-DD HH:MM:SS.ffffff" formats from SQLite.
     The old datetime.strptime(..., "%Y-%m-%d %H:%M:%S") crashed on fractional
     seconds that SQLite sometimes appends.
  2. Data fetch now LIMITs to the last 500 rows instead of reading the whole
     zone_logs table (which could be millions of rows after long operation).
"""
import sqlite3
import numpy as np
from datetime import datetime
from sklearn.linear_model import LinearRegression

from config import DATABASE_NAME


class FlowPredictor:
    def __init__(self):
        print("[FlowPredictor] Initialized Crowd Flow Forecasting Engine.")
        self.model = LinearRegression()

    def predict_next_interval(self, minutes_ahead=5):
        """
        Analyzes historical database zone counts to extrapolate future crowd volume.

        Returns a human-readable string like "~18 people" or an informational message.
        """
        try:
            conn = sqlite3.connect(DATABASE_NAME)
            c = conn.cursor()
            # FIX #2: LIMIT to last 500 rows — avoids fetching the full table
            c.execute(
                "SELECT timestamp, count FROM zone_logs ORDER BY timestamp DESC LIMIT 500"
            )
            rows = c.fetchall()
            conn.close()

            if len(rows) < 10:
                return "Awaiting more data..."

            # Reverse so rows are chronological (oldest first)
            rows = list(reversed(rows))

            X = []
            y = []

            # FIX #1: fromisoformat() handles both "HH:MM:SS" and "HH:MM:SS.ffffff"
            def _parse_ts(ts_str):
                """Safely parse SQLite timestamp strings including fractional seconds."""
                try:
                    return datetime.fromisoformat(ts_str)
                except ValueError:
                    # Last-resort fallback: strip sub-second part manually
                    return datetime.strptime(ts_str[:19], "%Y-%m-%d %H:%M:%S")

            base_time = _parse_ts(rows[0][0])

            for row in rows:
                t = _parse_ts(row[0])
                seconds_elapsed = (t - base_time).total_seconds()
                X.append([seconds_elapsed])
                y.append(row[1])

            X = np.array(X)
            y = np.array(y)

            # Train Scikit-Learn model on historical data
            self.model.fit(X, y)

            # Predict into the future
            future_seconds = X[-1][0] + (minutes_ahead * 60)
            prediction = self.model.predict([[future_seconds]])[0]

            future_count = max(0, int(round(prediction)))
            return f"~{future_count} people"

        except Exception as e:
            return f"Model Error: {e}"
