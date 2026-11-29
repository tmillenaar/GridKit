from gridkit.tile import Tile, average_data_tiles, count_tiles, sum_data_tiles


def _total_bounds(left_bounds, right_bounds):
    return (
        min(left_bounds[0], right_bounds[0]),
        min(left_bounds[1], right_bounds[1]),
        max(left_bounds[2], right_bounds[2]),
        max(left_bounds[3], right_bounds[3]),
    )


def total_bounds(grids):
    if len(grids) == 1:
        return grids[0].bounds

    combined_bounds = grids[0].bounds
    for grid in grids[1:]:
        combined_bounds = _total_bounds(combined_bounds, grid.bounds)
    return combined_bounds


def count(grids_or_tiles):
    """See :func:`gridkit.tile.count_tiles`"""
    if not all([isinstance(obj, Tile) for obj in grids_or_tiles]):
        raise TypeError("Plesae supply an iterable with gridkit.Tile objects")
    return count_tiles(grids_or_tiles)


def sum(grids_or_tiles):
    """See :func:`gridkit.tile.sum_data_tiles`"""
    if not all([isinstance(obj, Tile) for obj in grids_or_tiles]):
        raise TypeError("Plesae supply an iterable with gridkit.Tile objects")
    return sum_data_tiles(grids_or_tiles)


def mean(grids_or_tiles):
    """See :func:`gridkit.tile.average_data_tiles`"""
    if not all([isinstance(obj, Tile) for obj in grids_or_tiles]):
        raise TypeError("Plesae supply an iterable with gridkit.Tile objects")
    return average_data_tiles(grids_or_tiles)
