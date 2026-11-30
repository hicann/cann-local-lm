"""converter package."""


def is_ascend_a3(target_soc: str | None) -> bool:
    return (target_soc or "").lower().startswith("ascend910_93")
