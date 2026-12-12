from tools.compare_facade_windows import compare


def test_distinct_windows_and_height_in_model_frame():
    def wall(start, boxes):
        return [dict(building=2, edge=4, start_xz=[start, 0], end_xz=[12, 0],
                     ground_y=1, openings=[dict(kind="window", bounds=b) for b in boxes])]

    old = wall(0, [[2, 0, 3, 1], [2, 3, 3, 4], [2.5, 0, 3.5, 1]])
    new = wall(1, [[1, 0, 2, 1], [5, 3, 6, 4]])
    assert list(compare(old, new)) == [
        (2, 4, 0, 0, 0.0), (2, 4, 1, None, None),
        (2, 4, 2, None, None), (2, 4, None, 1, None),
    ]
