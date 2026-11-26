def host_available_bytes() -> int:
    """Use available (not free) memory; constrain it by an active cgroup limit."""
    from pathlib import Path

    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, raw = line.partition(":")
        values[key] = int(raw.split()[0]) * 1024
    available = values["MemAvailable"]
    maximum = Path("/sys/fs/cgroup/memory.max")
    current = Path("/sys/fs/cgroup/memory.current")
    if maximum.is_file() and current.is_file():
        limit = maximum.read_text().strip()
        if limit != "max":
            available = min(available, max(0, int(limit) - int(current.read_text())))
    return available
