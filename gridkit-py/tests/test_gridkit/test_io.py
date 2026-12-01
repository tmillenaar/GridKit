import numpy
import pytest

from gridkit import (
    DataTile,
    RectGrid,
    Tile,
    raster_to_data_tile,
    read_raster,
    write_raster,
)

PATH = "tests/data/alps_landuse.tiff"
EXPECTED_CORNERS = [
    [4116200.0, 2624900.0],
    [4218700.0, 2624900.0],
    [4218700.0, 2575600.0],
    [4116200.0, 2575600.0],
]


def test_read_raster():
    tile = read_raster(PATH)

    assert isinstance(tile, DataTile)
    numpy.testing.assert_allclose(tile.corners(), EXPECTED_CORNERS)
    numpy.testing.assert_allclose(tile.get_grid().offset, (0, 0))
    assert tile.get_grid().dx == 100.0
    assert tile.get_grid().dy == 100.0
    assert tile.get_grid().crs.to_epsg() == 3035


def test_write_raster(tmp_path):
    data = numpy.arange(3 * 5).reshape(5, 3)
    data_tile = DataTile.from_bounds_as_rect(
        data, bounds=(-1, -2, 2, 3), nodata_value=-9999
    )

    filepath = write_raster(data_tile, tmp_path / "out.tiff")
    assert filepath.exists()
    assert filepath.is_file()
    assert filepath.suffix == ".tiff"

    result = raster_to_data_tile(filepath)
    numpy.testing.assert_allclose(result, data)
    numpy.testing.assert_allclose(result.get_grid().offset, data_tile.get_grid().offset)
    assert result.get_grid().rotation == 0
    numpy.testing.assert_allclose(result.get_grid().dx, data_tile.get_grid().dx)
    numpy.testing.assert_allclose(result.get_grid().dy, data_tile.get_grid().dy)
    numpy.testing.assert_allclose(result.corners(), data_tile.corners())
    numpy.testing.assert_allclose(result.start_id, data_tile.start_id)


def test_write_raster_data_tile(tmp_path):
    grid = RectGrid(dx=0.2, dy=0.3)
    tile = Tile(grid, (-1, -2), 4, 5)
    data = numpy.arange(tile.nx * tile.ny).reshape(tile.ny, tile.nx)
    data_tile = tile.to_data_tile(data)

    filepath = write_raster(data_tile, tmp_path / "out.tiff")
    assert filepath.exists()
    assert filepath.is_file()
    assert filepath.suffix == ".tiff"

    result = read_raster(filepath)
    numpy.testing.assert_allclose(result, data)
    numpy.testing.assert_allclose(result.get_grid().offset, grid.offset)
    assert result.get_grid().rotation == 0
    numpy.testing.assert_allclose(result.get_grid().dx, grid.dx)
    numpy.testing.assert_allclose(result.get_grid().dy, grid.dy)
    numpy.testing.assert_allclose(result.start_id, tile.start_id)


def test_write_raster_requires_data_tile(tmp_path):
    with pytest.raises(TypeError):
        write_raster(numpy.arange(3), tmp_path / "out.tiff")


def test_raster_to_data_tile():
    tile = raster_to_data_tile(PATH)

    assert isinstance(tile, DataTile)
    numpy.testing.assert_allclose(tile.corners(), EXPECTED_CORNERS)
    assert tile.get_grid().dx == 100.0
    assert tile.get_grid().dy == 100.0
    assert tile.get_grid().crs.to_epsg() == 3035


def test_raster_to_data_tile_matches_read_raster():
    expected = read_raster(PATH)
    result = raster_to_data_tile(PATH)

    numpy.testing.assert_allclose(result, expected)
    numpy.testing.assert_allclose(result.corners(), expected.corners())
    numpy.testing.assert_allclose(result.get_grid().offset, expected.get_grid().offset)
    numpy.testing.assert_allclose(result.start_id, expected.start_id)
