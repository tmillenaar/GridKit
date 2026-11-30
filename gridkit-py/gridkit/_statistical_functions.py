from gridkit.tile import Tile, average_data_tiles, count_tiles, sum_data_tiles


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
