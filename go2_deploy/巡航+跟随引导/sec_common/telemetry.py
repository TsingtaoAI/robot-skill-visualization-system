"""Freshness at the console HTTP boundary; never compare different host clocks."""
import math


def finite_age(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def received_navigation(nav, elapsed_s):
    result = dict(nav)
    age = nav.get("telemetry_age_s")
    result["telemetry_age_s"] = age + elapsed_s if finite_age(age) and finite_age(elapsed_s) else None
    return result


def navigation_is_fresh(nav, elapsed_s=0, max_age_s=5):
    evidence = nav.get("status_evidence")
    if evidence is not None and evidence.get("freshness") != "fresh":
        return False
    current = nav.get("current") or {}
    age = nav.get("telemetry_age_s")
    return bool(current.get("active") and current.get("id")
                and nav.get("session_id") == current["id"]
                and finite_age(age) and finite_age(elapsed_s)
                and age + elapsed_s <= max_age_s)
