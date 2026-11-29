from __future__ import annotations

import re
from pathlib import Path

from protocol import require

LINE = re.compile(r"([0-9a-f]+)-([0-9a-f]+) ([r-][w-][x-][ps]) ([0-9a-f]+) ([0-9a-f]+):([0-9a-f]+) ([0-9]+)(?:\s+.*)?")


def parse_maps(text):
    require(isinstance(text, str) and bool(text.strip()), "vma-observation-missing")
    result = []
    previous = 0
    for line in text.splitlines():
        match = LINE.fullmatch(line)
        require(match is not None, "vma-observation-malformed", line)
        start, end, permissions, offset, major, minor, inode = match.groups()
        start, end, offset = int(start, 16), int(end, 16), int(offset, 16)
        require(previous <= start < end, "vma-observation-malformed", line)
        result.append((start, end, offset, permissions, (int(major, 16), int(minor, 16), int(inode))))
        previous = end
    return result


def normalized(extents):
    result = []
    for extent in sorted(extents):
        if result:
            start, end, offset, permissions, backing = result[-1]
            if (end == extent[0] and offset + end - start == extent[2]
                    and permissions == extent[3] and backing == extent[4]):
                result[-1] = (start, extent[1], offset, permissions, backing)
                continue
        result.append(extent)
    return result


def validate_maps(text, expected, released, backings):
    observed = parse_maps(text)
    require(isinstance(expected, list) and isinstance(released, list), "vma-checkpoint-malformed")
    for address, size in released:
        require(type(address) is int and type(size) is int and address > 0 and size > 0,
                "vma-checkpoint-malformed")
        residual = [extent for extent in observed if extent[0] < address + size and address < extent[1]]
        require(not residual, "residual-reservation", {"range": [address, address + size],
                "residual_or_range_reuse": residual})
    wanted = []
    for address, size, backing in expected:
        require(type(address) is int and type(size) is int and address > 0 and size > 0
                and backing in backings, "vma-checkpoint-malformed")
        end = address + size
        coverage = []
        for start, stop, offset, permissions, identity in observed:
            if start < end and address < stop:
                clipped_start, clipped_end = max(start, address), min(stop, end)
                coverage.append((clipped_start, clipped_end, offset + clipped_start - start,
                                 permissions, identity))
        extent = (address, end, 0, "rw-s", backing)
        require(normalized(coverage) == [extent], "mapping-coverage", {"expected": extent, "actual": coverage})
        wanted.append(extent)
    actual = [extent for extent in observed if extent[4] in backings]
    require(normalized(actual) == normalized(wanted), "unexpected-backing-extent",
            {"expected": wanted, "actual": actual})
    return True


def validate_reservation(text, address, size):
    require(type(address) is int and type(size) is int and address > 0 and size > 0,
            "vma-checkpoint-malformed")
    observed = parse_maps(text)
    end = address + size
    cursor = address
    coverage = []
    for start, stop, offset, permissions, backing in observed:
        if start < end and address < stop:
            clipped_start, clipped_end = max(start, address), min(stop, end)
            coverage.append((clipped_start, clipped_end, offset, permissions, backing))
            require(clipped_start == cursor and offset == 0 and permissions == "---p"
                    and backing == (0, 0, 0), "reservation-coverage", coverage)
            cursor = clipped_end
    require(cursor == end, "reservation-coverage", {"range": [address, end], "actual": coverage})
    return True


def read_maps(pid):
    try:
        text = Path(f"/proc/{pid}/maps").read_text()
    except OSError as error:
        require(False, "vma-observation-unavailable", str(error))
    parse_maps(text)
    return text


def self_tests():
    backing = (0, 1, 123)
    identities = {backing}
    merged = "1000-3000 rw-s 00000000 00:01 123 /memfd:test (deleted)\n"
    split = "1000-2000 rw-s 00000000 00:01 123 /arbitrary\n2000-3000 rw-s 00001000 00:01 123\n"
    expected = [(0x1000, 0x2000, backing)]
    validate_maps(merged, expected, [], identities)
    validate_maps(split, expected, [], identities)
    aliases = merged + "5000-7000 rw-s 00000000 00:01 123\n"
    validate_maps(aliases, expected + [(0x5000, 0x2000, backing)], [], identities)
    validate_maps("9000-a000 r--p 00000000 00:00 0\n", [], [(0x1000, 0x2000)], identities)
    from protocol import reject
    for altered in (merged.replace("123", "124"), merged.replace("00:01", "01:01"),
                    merged.replace("00000000", "00001000"), merged.replace("rw-s", "rw-p"),
                    merged.replace("rw-s", "r--s"), merged.replace("3000", "2000"),
                    split.replace("2000-3000", "2800-3000")):
        reject(lambda: validate_maps(altered, expected, [], identities), "mapping-coverage")
    reject(lambda: validate_maps(aliases, expected, [], identities), "unexpected-backing-extent")
    reject(lambda: validate_maps(merged, [], [(0x1000, 0x2000)], identities), "residual-reservation")
    reject(lambda: validate_maps(None, expected, [], identities), "vma-observation-missing")
    reject(lambda: validate_maps("", expected, [], identities), "vma-observation-missing")
    reject(lambda: validate_maps("broken", expected, [], identities), "vma-observation-malformed")
    reject(lambda: validate_maps(merged + merged, expected, [], identities), "vma-observation-malformed")
    reject(lambda: validate_maps(merged, None, [], identities), "vma-checkpoint-malformed")
    reservation = "1000-3000 ---p 00000000 00:00 0\n"
    validate_reservation(reservation, 0x1000, 0x2000)
    validate_reservation("800-3800 ---p 00000000 00:00 0\n", 0x1000, 0x2000)
    validate_reservation("1000-2000 ---p 00000000 00:00 0\n"
                         "2000-3000 ---p 00000000 00:00 0\n", 0x1000, 0x2000)
    for altered in (reservation.replace("3000", "2000"),
                    reservation.replace("1000-3000", "2000-3000"),
                    reservation.replace("---p", "rw-p"),
                    reservation.replace("---p", "---s"),
                    reservation.replace("00000000", "00001000"),
                    reservation.replace("00:00 0", "00:01 123"),
                    "9000-a000 r--p 00000000 00:00 0\n"):
        reject(lambda: validate_reservation(altered, 0x1000, 0x2000), "reservation-coverage")
