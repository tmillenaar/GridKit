from gridkit._statistical_functions import count, mean, sum, total_bounds
from gridkit.base_grid import BaseGrid
from gridkit.deprecation import get_deprecation_warnings, set_deprecation_warnings
from gridkit.gridkit_rs import get_num_threads as _get_num_threads
from gridkit.gridkit_rs import set_num_threads as _set_num_threads
from gridkit.hex_grid import BoundedHexGrid, HexGrid
from gridkit.index import GridIndex, validate_index
from gridkit.io import raster_to_data_tile, read_raster, write_raster
from gridkit.rect_grid import BoundedRectGrid, RectGrid
from gridkit.tile import DataTile, Tile
from gridkit.tri_grid import BoundedTriGrid, TriGrid
from gridkit.version import __version__


def get_num_threads() -> int:
    """The number of worker threads the parallel grid queries will use.

    Returns
    -------
    `int`
        The number of worker threads currently used by GridKit's parallel
        grid queries.
    """
    return _get_num_threads()


def set_num_threads(threads: int | None = None) -> None:
    """Set the number of worker threads used by the parallel grid queries.

    Parameters
    ----------
    threads: `int` (optional)
        The number of worker threads to use. Must be ``>= 1``.
        Pass ``None`` to restore the default (the number of physical cores).
        Default: None.

    Raises
    ------
    ValueError
        If ``threads`` is smaller than 1.
    RuntimeError
        If GridKit was built without the ``parallel`` feature.

    Notes
    -----
    If the thread pool has already been created, it is rebuilt with the new
    worker count. Active queries finish on the old pool while new queries use
    the replacement.
    """
    _set_num_threads(threads)
