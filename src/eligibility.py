RETURN_WINDOWS = {
    "FR": 30,
    "UK": 14
}

def check_return(
    market,
    purchase_age_days=None,
    unused=None,
    original_packaging=None,
    smoke=None,
    overheating=None
    ):
    if market not in RETURN_WINDOWS:
        raise ValueError("Unsupported marketplace")

    flags = {
    "unused": unused,
    "original_packaging": original_packaging,
    "smoke": smoke,
    "overheating": overheating,
    }
    for name, value in flags.items():
        if value is not None and type(value) is not bool:
            raise ValueError(f"{name} must be True, False, or None")

    # Safety takes priority when an incident is confirmed
    if smoke is True or overheating is True:
        return {
            "route": "escalate",
            "policy_id": f"{market}-ESCALATE",
            "reason": "Confirmed smoke or overheating"
        }

    window = RETURN_WINDOWS[market]

    # Validate numerical input
    if purchase_age_days is not None:
        if type(purchase_age_days) is not int or purchase_age_days < 0:
            raise ValueError("Purchase age must be a nonnegative integer")

    conditions = {
        "within_return_window": (
            None if purchase_age_days is None
            else purchase_age_days <= window
        ),
        "unused": unused,
        "original_packaging": original_packaging
    }

    failed = [
        name for name, value in conditions.items()
        if value is False
    ]

    missing = [
        name for name, value in conditions.items()
        if value is None
    ]

    # A confirmed failure means the return is ineligible
    if failed:
        route = "not_eligible"
        reason = "Failed conditions: " + ", ".join(failed)

    # Unknown information requires clarification
    elif missing:
        route = "clarify"
        reason = "Missing conditions: " + ", ".join(missing)

    else:
        route = "return"
        reason = "All return conditions satisfied"

    return {
        "route": route,
        "policy_id": f"{market}-RETURN",
        "return_window_days": window,
        "reason": reason
    }
