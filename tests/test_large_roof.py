import numpy as np

from recon.large_roof import detect_industrial_buildings, extract_primary_roof
from recon.lod_buildings import build_mesh_from_buildings, _point_in_poly


def test_primary_roof_excludes_road_and_keeps_measured_raised_strip():
    x, z = np.meshgrid(np.arange(80), np.arange(55))
    roof = (x >= 7) & (x < 73) & (z >= 8) & (z < 42)
    strip = (x >= 22) & (x < 52) & (z >= 19) & (z < 24)
    y = np.where(strip, 15.0, np.where(roof, 12.5, 0.0))
    grid = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(float)
    points = np.concatenate([grid + [offset, 0, offset]
                             for offset in (0.1, 0.3, 0.6)])

    main, raised = extract_primary_roof(points)
    assert main.ground_y == 0.0
    assert main.eaves_y == 12.5
    assert not _point_in_poly(np.array([[40.0, 47.0]]), main.footprint_xz)[0]
    assert raised.ground_y == main.eaves_y
    assert raised.eaves_y == 15.0
    _, _, _, materials = build_mesh_from_buildings(
        [main, raised], use_default_envelope=False)
    assert "roof" in materials
    assert "parapet" not in materials


def test_adjacent_roof_keeps_open_gap_and_ignores_low_parallel_strip():
    x, z = np.meshgrid(np.arange(100), np.arange(75))
    hall = (x >= 8) & (x < 88) & (z >= 8) & (z < 42)
    neighbor = (x >= 25) & (x < 75) & (z >= 47) & (z < 56)
    road = (z >= 61) & (z < 69)
    y = np.where(hall, 13.0, np.where(neighbor, 21.0, np.where(road, 1.0, 0.0)))
    grid = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(float)
    points = np.concatenate([grid + [offset, 0, offset]
                             for offset in (0.1, 0.3, 0.6)])

    default, = extract_primary_roof(points)
    main, adjacent = extract_primary_roof(points, include_adjacent=True)
    np.testing.assert_array_equal(main.footprint_xz, default.footprint_xz)
    assert adjacent.kind == "building"
    assert adjacent.eaves_y == 21.0
    assert adjacent.ground_y == 0.0
    assert adjacent.footprint_xz[:, 1].min() - main.footprint_xz[:, 1].max() >= 4.0
    assert _point_in_poly(np.array([[50.0, 51.0]]), adjacent.footprint_xz)[0]
    assert not _point_in_poly(np.array([[50.0, 65.0]]), adjacent.footprint_xz)[0]

    points[points[:, 1] == 21.0, 1] = 0.0
    main_only, = extract_primary_roof(points, include_adjacent=True)
    np.testing.assert_array_equal(main_only.footprint_xz, default.footprint_xz)


def test_industrial_route_requires_supported_projection_and_separate_neighbor():
    x, z = np.meshgrid(np.arange(105), np.arange(75))
    hall = (x >= 8) & (x < 90) & (z >= 8) & (z < 42)
    raised = hall & (x >= 25) & (x < 65) & (z >= 18) & (z < 23)
    neighbor = (x >= 24) & (x < 76) & (z >= 47) & (z < 56)
    y = np.where(raised, 15.5, np.where(hall, 13.0, np.where(neighbor, 21.0, 0.0)))
    grid = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(float)
    points = np.concatenate([grid + [offset, 0, offset]
                             for offset in (0.1, 0.3, 0.6)])

    buildings = detect_industrial_buildings(points)
    assert [building.kind for building in buildings] == ["building", "roof_structure", "building"]
    assert detect_industrial_buildings(points[points[:, 2] < 38]) is None

    flat = points.copy()
    flat[flat[:, 1] == 15.5, 1] = 13.0
    assert detect_industrial_buildings(flat) is None

    points[points[:, 1] == 21.0, 1] = 0.0
    assert detect_industrial_buildings(points) is None


def test_main_roof_discards_same_height_patch_joined_by_a_narrow_strip():
    x, z = np.meshgrid(np.arange(200), np.arange(180))
    hall = (x >= 15) & (x < 175) & (z >= 10) & (z < 90)
    strip = hall & (x >= 50) & (x < 105) & (z >= 11) & (z < 15)
    neck = (x >= 95) & (x < 99) & (z >= 90) & (z < 145)
    outside = (x >= 80) & (x < 115) & (z >= 145) & (z < 168)
    y = np.where(strip, 15.5, np.where(hall | neck | outside, 13.0, 0.0))
    grid = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(float)
    points = np.concatenate([grid + [offset, 0, offset]
                             for offset in (0.1, 0.3, 0.6)])

    messages = []
    main, raised = extract_primary_roof(points, log=messages.append)
    assert any("外围连接" in message or "狭窄连接" in message for message in messages)
    assert main.eaves_y == 13.0
    assert _point_in_poly(np.array([[100.0, 50.0]]), main.footprint_xz)[0]
    assert not _point_in_poly(np.array([[97.0, 115.0]]), main.footprint_xz)[0]
    assert raised.kind == "roof_structure"
    assert raised.eaves_y == 15.5


def test_wide_survey_prefers_prominent_neighbor_over_larger_low_shed():
    x, z = np.meshgrid(np.arange(110), np.arange(105))
    hall = (x >= 12) & (x < 98) & (z >= 30) & (z < 75)
    neighbor = (x >= 25) & (x < 75) & (z >= 80) & (z < 89)
    shed = (x >= 8) & (x < 100) & (z >= 10) & (z < 22)
    y = np.select([hall, neighbor, shed], [13., 24., 7.], default=0.)
    grid = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    points = np.concatenate([grid + [s, 0, s] for s in (.1,.3,.6)])
    main, adjacent = extract_primary_roof(points, include_adjacent=True)
    assert main.eaves_y == 13
    assert adjacent.eaves_y == 24
