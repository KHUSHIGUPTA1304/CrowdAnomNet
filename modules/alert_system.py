"""
Alert System — configurable alert engine with cooldown logic.
"""
import time
import smtplib
from email.message import EmailMessage
import threading

from config import MAX_CAPACITY, ALERT_COOLDOWN_SEC, ALERT_RULES


class AlertSystem:
    """Generates alerts based on crowd metrics. Uses cooldown to avoid spam."""

    def __init__(self):
        # {alert_type: last_trigger_time}
        self._last_triggered = {}
        self.active_alerts    = []   # alerts triggered THIS frame (for DB logging)
        self.displayed_alerts = []   # alerts shown on HUD (persists for cooldown duration)

    def _can_trigger(self, alert_type: str) -> bool:
        """Check cooldown: don't repeat the same alert too quickly."""
        last = self._last_triggered.get(alert_type, 0)
        return (time.time() - last) >= ALERT_COOLDOWN_SEC

    def _trigger(self, alert_type: str, message: str, severity: str = "WARNING"):
        """Register an alert if cooldown has passed."""
        if self._can_trigger(alert_type):
            alert = {
                "type": alert_type,
                "message": message,
                "severity": severity,
                "timestamp": time.time(),
            }
            self.active_alerts.append(alert)
            self.displayed_alerts.append(alert)   # also add to persistent HUD list
            self._last_triggered[alert_type] = time.time()
            print(f'[ALERT][{severity}] {message}')

            # Dispatch email for CRITICAL alerts
            from config import ENABLE_EMAIL_ALERTS
            if severity == "CRITICAL" and ENABLE_EMAIL_ALERTS:
                self._dispatch_email_async(alert_type, message)

            return alert
        return None

    def _dispatch_email_async(self, alert_type, message):
        """Send an email asynchronously without blocking the video pipeline."""
        from config import SMTP_SERVER, SMTP_PORT, SENDER_EMAIL, SENDER_PASSWORD, RECEIVER_EMAILS
        
        def send_email():
            if not SENDER_EMAIL or not SENDER_PASSWORD or "your.email" in SENDER_EMAIL:
                print(f"[Email System] ⚠️ Email blocked: Please configure SMTP credentials in config.py")
                return
                
            try:
                msg = EmailMessage()
                msg.set_content(f"CrowdSense Alert Triggered:\n\nType: {alert_type}\nDetails: {message}\nTimestamp: {time.ctime()}")
                msg['Subject'] = f"CRITICAL CrowdSense Alert: {alert_type}"
                msg['From'] = f"CrowdSense AI <{SENDER_EMAIL}>"
                msg['To'] = ", ".join(RECEIVER_EMAILS)
                
                with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
                    server.starttls()
                    server.login(SENDER_EMAIL, SENDER_PASSWORD)
                    server.send_message(msg)
                print(f"[Email System] ✅ Dispatched CRITICAL alert to {len(RECEIVER_EMAILS)} receivers.")
            except Exception as e:
                print(f"[Email System] ⚠️ Failed to send email: {e}")

        threading.Thread(target=send_email, daemon=True).start()

    def evaluate(self, total_count: int, violations: list = None, overflowing_zones: list = None):
        """
        Run all enabled alert rules against current metrics.
        Returns list of newly triggered alerts this frame.
        """
        # Reset only the per-frame trigger list, NOT displayed_alerts.
        # displayed_alerts persists until alerts expire past their cooldown window,
        # so the HUD shows each alert for its full cooldown duration.
        self.active_alerts = []

        # Expire old displayed alerts (older than cooldown window)
        now = time.time()
        self.displayed_alerts = [
            a for a in self.displayed_alerts
            if (now - a["timestamp"]) < ALERT_COOLDOWN_SEC
        ]

        # Rule: Global capacity exceeded
        if ALERT_RULES.get("capacity_exceeded") and total_count >= MAX_CAPACITY:
            self._trigger(
                "capacity_exceeded",
                f"CAPACITY EXCEEDED! {total_count}/{MAX_CAPACITY} people detected.",
                severity="CRITICAL",
            )

        # Rule: Zone overflow
        if ALERT_RULES.get("zone_overflow") and overflowing_zones:
            for oz in overflowing_zones:
                self._trigger(
                    f'zone_overflow_{oz["zone"]}',
                    f'Zone "{oz["zone"]}" overflow: {oz["count"]}/{oz["max"]}',
                    severity="WARNING",
                )

        # Rule: High social distancing violations
        if ALERT_RULES.get("social_distance_violations") and violations:
            if len(violations) >= 3:
                self._trigger(
                    "social_distance_mass",
                    f'{len(violations)} social distancing violations detected!',
                    severity="WARNING",
                )

        return self.active_alerts
