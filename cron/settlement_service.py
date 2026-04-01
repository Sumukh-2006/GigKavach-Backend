"""
cron/settlement_service.py — Daily Payout Settlement
────────────────────────────────────────────────────
Runs at 11:55 PM Daily.
Aggregates all disruption data for the day, calculates total hours per worker,
and triggers the final payout settlement via the payout service.
"""
import logging
import asyncio
from datetime import datetime, date, time, timedelta, timezone
from typing import List, Dict, Any, Tuple

logger = logging.getLogger("gigkavach.settlement")


# ─── DB Helpers ──────────────────────────────────────────────────────────────

def _get_active_worker_policies() -> List[Dict[str, Any]]:
    """
    Fetch all active workers with their active policies from Supabase.

    Returns a list of dicts, each containing:
        id, upi_id, plan, shift, policies (list of active policy dicts)
    """
    try:
        from utils.supabase_client import get_supabase
        from config.settings import settings
        sb = get_supabase()
        if not sb or not settings.SUPABASE_URL:
            logger.warning("[SETTLEMENT] Supabase not configured — skipping worker fetch")
            return []

        # Fetch active workers
        workers_resp = (
            sb.table("workers")
            .select("id, upi_id, plan, shift, is_active")
            .eq("is_active", True)
            .limit(500)
            .execute()
        )
        if not workers_resp.data:
            return []

        workers = workers_resp.data

        # Attach their active policies
        worker_ids = [w["id"] for w in workers]
        policies_resp = (
            sb.table("policies")
            .select("worker_id, id, plan, shift, is_active")
            .eq("is_active", True)
            .in_("worker_id", worker_ids)
            .execute()
        )
        policies_by_worker: Dict[str, list] = {}
        for p in (policies_resp.data or []):
            policies_by_worker.setdefault(p["worker_id"], []).append(p)

        for w in workers:
            w["policies"] = policies_by_worker.get(w["id"], [])

        logger.info(f"[SETTLEMENT] Fetched {len(workers)} active workers")
        return workers

    except Exception as e:
        logger.error(f"[SETTLEMENT] Failed to fetch active workers: {e}")
        return []


def _get_todays_disruptions(day_start: datetime) -> List[Tuple[datetime, datetime, int]]:
    """
    Fetch disruption windows from dci_logs for today (DCI ≥ trigger threshold).

    Returns a list of (start_dt, end_dt, peak_dci_score) tuples.
    Each consecutive block of DCI logs above the threshold counts as one window.
    """
    try:
        from utils.supabase_client import get_supabase
        from config.settings import settings
        sb = get_supabase()
        if not sb or not settings.SUPABASE_URL:
            logger.warning("[SETTLEMENT] Supabase not configured — no disruption data")
            return []

        day_end = day_start + timedelta(days=1)

        resp = (
            sb.table("dci_logs")
            .select("pincode, total_score, created_at")
            .gte("created_at", day_start.isoformat())
            .lt("created_at", day_end.isoformat())
            .gte("total_score", settings.DCI_TRIGGER_THRESHOLD)
            .order("created_at", desc=False)
            .limit(1000)
            .execute()
        )

        logs = resp.data or []
        if not logs:
            return []

        # Group consecutive log entries (~5-min intervals) into disruption windows
        windows: List[Tuple[datetime, datetime, int]] = []
        if not logs:
            return windows

        window_start = datetime.fromisoformat(logs[0]["created_at"])
        if window_start.tzinfo is None:
            window_start = window_start.replace(tzinfo=timezone.utc)
        window_end = window_start
        peak_dci = logs[0]["total_score"]

        for log in logs[1:]:
            log_time = datetime.fromisoformat(log["created_at"])
            if log_time.tzinfo is None:
                log_time = log_time.replace(tzinfo=timezone.utc)

            gap_minutes = (log_time - window_end).total_seconds() / 60
            if gap_minutes <= 10:  # Same disruption window (≤10 min gap)
                window_end = log_time
                peak_dci = max(peak_dci, log["total_score"])
            else:
                windows.append((window_start, window_end, int(peak_dci)))
                window_start = log_time
                window_end = log_time
                peak_dci = log["total_score"]

        windows.append((window_start, window_end, int(peak_dci)))
        logger.info(f"[SETTLEMENT] Found {len(windows)} disruption windows for today")
        return windows

    except Exception as e:
        logger.error(f"[SETTLEMENT] Failed to fetch disruption windows: {e}")
        return []


def get_worker_baseline(worker_id: str, plan: str = "basic") -> float:
    """
    Fetch a worker's estimated daily baseline earnings.

    Tries to get it from the most recent activity log; falls back to
    plan-based tier defaults when no activity data is available.
    """
    _PLAN_DEFAULTS = {
        "basic": 800.0,
        "plus": 1100.0,
        "pro": 1500.0,
    }

    try:
        from utils.supabase_client import get_supabase
        from config.settings import settings
        sb = get_supabase()
        if not sb or not settings.SUPABASE_URL:
            return _PLAN_DEFAULTS.get(plan.lower(), 800.0)

        resp = (
            sb.table("activity_log")
            .select("estimated_earnings")
            .eq("worker_id", worker_id)
            .order("log_date", desc=True)
            .limit(7)
            .execute()
        )

        records = resp.data or []
        if records:
            earnings = [r["estimated_earnings"] for r in records if r.get("estimated_earnings", 0) > 0]
            if earnings:
                baseline = sum(earnings) / len(earnings)
                logger.debug(f"[BASELINE] Worker {worker_id}: avg ₹{baseline:.0f} from {len(earnings)} days")
                return round(baseline, 2)

    except Exception as e:
        logger.warning(f"[BASELINE] DB lookup failed for {worker_id}: {e}")

    # Fallback to plan-based default
    return _PLAN_DEFAULTS.get(plan.lower() if plan else "basic", 800.0)


# ─── Main Settlement Job ──────────────────────────────────────────────────────

async def run_daily_settlement():
    """Main settlement loop triggered by APScheduler at 11:55 PM."""
    logger.info("🌓 SYSTEM SETTLEMENT INITIATED (11:55 PM)...")

    # 1. Determine the day boundary
    now = datetime.now(timezone.utc)
    day_start = datetime.combine(now.date(), time.min).replace(tzinfo=timezone.utc)

    # 2. Fetch disruption windows from DCI logs
    disruption_windows = _get_todays_disruptions(day_start)
    if not disruption_windows:
        logger.info("[SETTLEMENT] No disruption events today. Exiting.")
        return

    # 3. Fetch active workers with their policies
    workers = _get_active_worker_policies()
    if not workers:
        logger.warning("[SETTLEMENT] No active workers found. Exiting.")
        return

    settled_count = 0
    rejected_count = 0

    # 4. Iterate through all workers with active policies
    for worker in workers:
        worker_id = worker["id"]
        active_policies = [
            p for p in (worker.get("policies") or []) if p.get("is_active")
        ]
        if not active_policies:
            continue

        policy = active_policies[0]  # Use most recent active policy

        for d_start, d_end, d_score in disruption_windows:
            # 5. Eligibility check firewall
            from services.eligibility_service import check_eligibility
            eligible, reason = check_eligibility(worker_id, dci_event={
                "disruption_start": d_start.isoformat(),
                "shift_affected":   policy.get("shift", "day"),
                "dci_score":        d_score,
            })

            if not eligible:
                logger.debug(f"[SETTLEMENT] ❌ Ineligible: worker={worker_id} reason={reason}")
                rejected_count += 1
                continue

            # 6. Calculate payout via service layer
            try:
                duration_hours = (d_end - d_start).total_seconds() / 3600
                duration_minutes = int(duration_hours * 60)
                plan = worker.get("plan", "basic")
                baseline = get_worker_baseline(worker_id, plan=plan)

                from services.payout_service import calculate_payout as svc_calculate_payout

                payout_result = svc_calculate_payout(
                    baseline_earnings=baseline,
                    disruption_duration=min(duration_minutes, 480),
                    dci_score=d_score,
                    worker_id=worker_id,
                    city="Mumbai",        # Nearest model proxy for Bengaluru (model trained on Chennai/Delhi/Mumbai)
                    zone_density="Mid",
                    shift=policy.get("shift", "day").capitalize(),
                    disruption_type="Rain",
                    hour_of_day=d_start.hour,
                    day_of_week=d_start.weekday(),
                    include_confidence=False,
                )


                payout_amount = payout_result.get("payout", 0.0)
                logger.info(f"✅ SETTLED: Worker {worker_id} | Amount: ₹{payout_amount:.2f}")
                settled_count += 1

                # 7. Trigger WhatsApp settlement alert
                try:
                    from services.whatsapp_service import send_settlement_alert
                    await send_settlement_alert(
                        worker_id=worker_id,
                        amount=payout_amount,
                        upi_id=worker.get("upi_id", "your UPI"),
                        ref=f"RZP_SETTLE_{str(worker_id)[:4].upper()}",
                    )
                except Exception as wa_err:
                    logger.warning(f"[SETTLEMENT] WhatsApp alert failed for {worker_id}: {wa_err}")

            except Exception as e:
                logger.error(f"[SETTLEMENT] Payout failed for worker {worker_id}: {e}")

    logger.info(
        f"🏁 DAILY SETTLEMENT COMPLETED | Settled: {settled_count} | Rejected: {rejected_count}"
    )


if __name__ == "__main__":
    asyncio.run(run_daily_settlement())
