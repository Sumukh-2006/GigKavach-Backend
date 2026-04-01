"""
services/eligibility_service.py
──────────────────────────────
Enforces strict policy and fraud eligibility rules before allowing a payout.
Queries Supabase for live worker data; falls back to a safe deny-all stub
only when Supabase credentials are not configured.
"""

from datetime import datetime, timezone, timedelta
import logging
from config.settings import settings

logger = logging.getLogger("gigkavach.eligibility")


def _get_worker_policy(worker_id: str) -> dict | None:
    """
    Fetch the active policy for a worker from Supabase.
    Returns a dict with: status, coverage_start, shift, last_active
    or None if not found.
    """
    try:
        from utils.supabase_client import get_supabase
        sb = get_supabase()
        if not sb or not settings.SUPABASE_URL:
            logger.warning("[ELIGIBILITY] Supabase not configured — cannot verify worker policy")
            return None

        # Query worker record for coverage and activity info
        resp = (
            sb.table("workers")
            .select("id, is_active, coverage_active_from, shift, last_seen_at, plan")
            .eq("id", worker_id)
            .limit(1)
            .execute()
        )
        if not resp.data:
            logger.debug(f"[ELIGIBILITY] Worker {worker_id} not found in DB")
            return None

        row = resp.data[0]

        # Check for an active policy in the policies table
        policy_resp = (
            sb.table("policies")
            .select("id, is_active, shift, plan")
            .eq("worker_id", worker_id)
            .eq("is_active", True)
            .limit(1)
            .execute()
        )
        policy_shift = row.get("shift", "Morning")
        if policy_resp.data:
            policy_shift = policy_resp.data[0].get("shift", policy_shift)

        return {
            "status": "active" if row.get("is_active") else "inactive",
            "coverage_start": row.get("coverage_active_from"),
            "shift": (policy_shift or "Morning").capitalize(),
            "last_active": row.get("last_seen_at"),
        }

    except Exception as e:
        logger.error(f"[ELIGIBILITY] DB lookup failed for worker {worker_id}: {e}")
        return None


def check_eligibility(worker_id: str, dci_event: dict) -> tuple[bool, str]:
    """
    Core gatekeeper function. Validates 4 strict rules before payout pipeline begins.

    Rules:
      1. Worker has an active policy (is_active = true)
      2. 24-hr coverage delay has passed since registration
      3. Disruption occurred during the worker's registered shift window
      4. Worker was recently active on the platform (or it's a catastrophic event)

    Args:
        worker_id: The worker's UUID
        dci_event: dict with disruption_start, shift_affected, dci_score, etc.

    Returns:
        (True, "ELIGIBLE_FOR_PAYOUT") or (False, "REASON_CODE")
    """
    policy = _get_worker_policy(worker_id)

    # RULE 1: Active policy exists
    if not policy or policy.get("status") != "active":
        return False, "NO_ACTIVE_POLICY"

    disruption_time_str = dci_event.get("disruption_start")
    if not disruption_time_str:
        return False, "INVALID_DCI_EVENT"

    try:
        disruption_time = datetime.fromisoformat(disruption_time_str)
    except (ValueError, TypeError):
        return False, "INVALID_DISRUPTION_TIMESTAMP"

    # Ensure tz-aware comparison
    if disruption_time.tzinfo is None:
        disruption_time = disruption_time.replace(tzinfo=timezone.utc)

    coverage_start_str = policy.get("coverage_start")
    if not coverage_start_str:
        return False, "NO_COVERAGE_START"

    try:
        coverage_start = datetime.fromisoformat(coverage_start_str)
        if coverage_start.tzinfo is None:
            coverage_start = coverage_start.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return False, "INVALID_COVERAGE_START"

    # RULE 2: 24-hr coverage delay enforcement
    coverage_age_hours = (disruption_time - coverage_start).total_seconds() / 3600.0
    if coverage_age_hours < settings.COVERAGE_DELAY_HOURS:
        return False, f"COVERAGE_DELAY_LOCK_{settings.COVERAGE_DELAY_HOURS}H"

    # RULE 3: Shift window alignment
    from utils.datetime_utils import is_within_shift
    shift = policy.get("shift", "Morning")
    if not is_within_shift(shift, disruption_time):
        return False, f"SHIFT_MISMATCH_FOR_{shift.upper()}"

    # RULE 4: Recent platform activity OR catastrophic override
    ndma_active = dci_event.get("ndma_override_active", False)
    dci_score = dci_event.get("dci_score", 0)
    is_catastrophic = (dci_score >= settings.DCI_CATASTROPHIC_THRESHOLD) or ndma_active

    if not is_catastrophic:
        last_active_str = policy.get("last_active")
        if last_active_str:
            try:
                last_active = datetime.fromisoformat(last_active_str)
                if last_active.tzinfo is None:
                    last_active = last_active.replace(tzinfo=timezone.utc)
                time_since_active_hours = (disruption_time - last_active).total_seconds() / 3600.0
                if time_since_active_hours > 2.0:
                    return False, "NO_RECENT_PLATFORM_ACTIVITY"
            except (ValueError, TypeError):
                # If we can't parse last_active, skip the activity check rather than block
                logger.warning(f"[ELIGIBILITY] Could not parse last_active for worker {worker_id}")
        # If last_active is None and it's not catastrophic, allow (new worker case)

    return True, "ELIGIBLE_FOR_PAYOUT"
