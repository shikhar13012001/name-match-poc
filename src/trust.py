"""
Trust governance state machine.

This is deliberately NOT machine learning. It is an auditable state machine
that remembers which alternate payers a human reviewer has already approved
for an account, so the fifth payment from the same relative does not generate
a fifth manual review.

    none -> provisional -> trusted
                 \\           /
                  \\-> suspended <-/     (single rejection, asymmetric)

Rules:
  * A novel alternate payer starts at `none` and always goes to review.
  * Each approval increments evidence_count; at TRUST_PROMOTION_THRESHOLD
    the identity becomes `trusted` and can auto-resolve.
  * A single rejection suspends the identity immediately. Trust is hard to
    earn and easy to lose - that asymmetry is the fraud control.
  * Trust decays back to `provisional` after TRUST_STALENESS_DAYS of silence.

Everything is computed as-of a timestamp. Nothing about a transaction may be
derived from its own outcome or from anything that happened after it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta

from . import config as C

STATE_NONE = "none"
STATE_PROVISIONAL = "provisional"
STATE_TRUSTED = "trusted"
STATE_SUSPENDED = "suspended"


@dataclass
class TrustRecord:
    account_id: str
    identity_id: str
    name: str
    state: str = STATE_NONE
    evidence_count: int = 0
    rejection_count: int = 0
    first_seen: str | None = None
    last_seen: str | None = None
    history: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class TrustStore:
    """In-memory trust registry, keyed by (account_id, identity_id)."""

    def __init__(self) -> None:
        self.records: dict[tuple[str, str], TrustRecord] = {}

    # -- lookup ------------------------------------------------------------
    def get(self, account_id: str, identity_id: str) -> TrustRecord | None:
        return self.records.get((account_id, identity_id))

    def state_as_of(self, account_id: str, identity_id: str,
                    ts: str | datetime) -> str:
        """
        Trust state at a point in time, including staleness decay.

        Callers must pass the QUERY transaction's timestamp so that no future
        information leaks into the decision for that transaction.
        """
        rec = self.get(account_id, identity_id)
        if rec is None:
            return STATE_NONE
        if rec.state == STATE_TRUSTED and rec.last_seen:
            t = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts))
            last = datetime.fromisoformat(rec.last_seen)
            if (t - last) > timedelta(days=C.TRUST_STALENESS_DAYS):
                return STATE_PROVISIONAL
        return rec.state

    def account_records(self, account_id: str) -> list[TrustRecord]:
        return [r for (a, _), r in self.records.items() if a == account_id]

    # -- mutation ----------------------------------------------------------
    def _ensure(self, account_id: str, identity_id: str, name: str,
                ts: str) -> TrustRecord:
        key = (account_id, identity_id)
        if key not in self.records:
            self.records[key] = TrustRecord(
                account_id=account_id, identity_id=identity_id, name=name,
                first_seen=ts, last_seen=ts,
            )
        return self.records[key]

    def record_approval(self, account_id: str, identity_id: str, name: str,
                        ts: str, case_id: str | None = None) -> TrustRecord:
        rec = self._ensure(account_id, identity_id, name, ts)
        rec.evidence_count += 1
        rec.last_seen = ts

        if rec.state == STATE_SUSPENDED:
            # A suspended identity needs an explicit human reinstatement; a
            # further approval alone does not silently restore trust.
            rec.history.append({"ts": ts, "action": "approval_while_suspended",
                                "case_id": case_id, "state": rec.state})
            return rec

        if rec.evidence_count >= C.TRUST_PROMOTION_THRESHOLD:
            rec.state = STATE_TRUSTED
        else:
            rec.state = STATE_PROVISIONAL

        rec.history.append({"ts": ts, "action": "approval", "case_id": case_id,
                            "evidence_count": rec.evidence_count,
                            "state": rec.state})
        return rec

    def record_rejection(self, account_id: str, identity_id: str, name: str,
                         ts: str, case_id: str | None = None) -> TrustRecord:
        rec = self._ensure(account_id, identity_id, name, ts)
        rec.rejection_count += 1
        rec.last_seen = ts
        if rec.rejection_count >= C.TRUST_REJECTIONS_TO_SUSPEND:
            rec.state = STATE_SUSPENDED
        rec.history.append({"ts": ts, "action": "rejection", "case_id": case_id,
                            "rejection_count": rec.rejection_count,
                            "state": rec.state})
        return rec

    def record_auto_resolve(self, account_id: str, identity_id: str,
                            ts: str) -> None:
        rec = self.get(account_id, identity_id)
        if rec:
            rec.last_seen = ts
            rec.history.append({"ts": ts, "action": "auto_resolved",
                                "state": rec.state})

    # -- serialization -----------------------------------------------------
    def snapshot(self) -> list[dict]:
        return [r.to_dict() for r in self.records.values()]

    def summary(self) -> dict:
        from collections import Counter
        c = Counter(r.state for r in self.records.values())
        return {
            "total_identities_tracked": len(self.records),
            "by_state": dict(c),
            "promotion_threshold": C.TRUST_PROMOTION_THRESHOLD,
        }
