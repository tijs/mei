"""Measure logical draft-window sizes and isolate cursor-only rollback."""
import json


def main():
    width = 2047
    bytes_per_row = 5 * 2 * 8 * 128 * 2  # layers, K/V, heads, dim, BF16
    positions = []
    offset = 0
    measurements = []
    for count in (2046, 1, 8, 1, 8, 2048):
        chunk = list(range(offset, offset + count))
        offset += count
        incoming = chunk[-width:]
        # Generic rotating cache retains extra rows for early queries when
        # appending multiple tokens. DFlash only queries after the chunk.
        if len(incoming) == 1:
            generic = (positions + incoming)[-width:]
        else:
            generic = positions[-(width - 1):] + incoming
        positions = generic[-width:]
        assert positions == list(range(max(0, offset - width), offset))
        # Same context columns visible to each of the eight draft queries.
        for query in range(offset, offset + 8):
            assert [key for key in generic if query - key < 2048] == [
                key for key in positions if query - key < 2048]
        measurements.append({"offset": offset, "append": count, "generic_rows": len(generic),
                             "bounded_rows": len(positions), "bounded_bytes": len(positions) * bytes_per_row})

    # At wrap, an attempted append overwrites the oldest row. A cursor
    # rewind restores the offset but cannot restore the evicted value.
    ring = list(range(width))
    ring[0] = width
    expected = list(range(width))
    assert ring[1:] == expected[1:]
    assert ring[0] != expected[0]
    print(json.dumps({"logical_only": True, "window": 2048, "width": width,
                      "measurements": measurements,
                      "rejection_after_wrap": {"restored_offset": width, "rewound_cursor": 0,
                                               "first_row_expected": expected[0], "first_row_actual": ring[0]}},
                     indent=2))


if __name__ == "__main__":
    main()
