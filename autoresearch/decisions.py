"""Decision rules for offline comparisons. These do not promote candidates."""


def comparison_decision(*, rejected: bool, uncertain: bool) -> str:
    """A known failure overrides noise or incomplete supporting evidence."""
    if rejected:
        return "rejected"
    return "inconclusive" if uncertain else "accepted"


def speedup_decision(
    outputs_match: bool | None, baseline: float, candidate: float
) -> str:
    if outputs_match is None:
        return "inconclusive"
    if type(outputs_match) is not bool:
        raise ValueError("outputs_match must be true, false or null")
    return "accepted" if outputs_match and candidate < baseline else "rejected"
