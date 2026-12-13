.. _migration_guide:

Migrating from bounded grids to DataTiles
==========================================

GridKit 2.0 removes the bounded grid classes ``BoundedGrid``,
``BoundedRectGrid``, ``BoundedHexGrid`` and ``BoundedTriGrid``.
They are replaced by :class:`.DataTile`.

The most important difference is that a ``BoundedGrid`` was defined by the bounding box in
(minx, miny, maxx, maxy) whereas :class:`.DataTile` and :class:`.Tile` are defined
by their width and height in number of grid cells, and the grid-id of the bottom left cell
in the tile. This latter approach works in many scenario's whereas the bounds approach
becomes very awkward when grids are rotated.

Concpetually, a ``Tile`` lives on a grid. You could have a Tile with the same start-id,
width and height, but if the cell size is different, the same start-id will refer to a different
location in space. Therefore the Tile is tightly associated with the grid it lives on. The
grid is attached to the tile by composition. A reference to the grid can be obtained
through :meth:`.Tile.get_grid`. You cannot modify the grid directly. If you want to define
a tile that lives on a different grid, you will have to create a new Tile, which is made
easier with the :meth:`.Tile.update` method. While you could hypothetically create a new
:class:`.DataTile` with the same Tile data on a different grid by constructing a new :class:`.DataTile`
object, often this is not the correct way to work with spatial data. You will likely want to
resample the data (:meth:`.DataTile.resample`). Take a look at the :ref:`resampling example <example resampling>`
or the :ref:`coordinate transformation example <example coordinate transformations>`.

Initializing DataTiles from data
--------------------------------

The :class:`.DataTile` is meant to be a grid-agnostic implementation in the sense that it operates
the same regardless of the grid type it is associated with.

.. list-table::
   :header-rows: 1

   * - Bounded grid
     - Replacement
   * - ``BoundedRectGrid``
     - :class:`.DataTile` on a :class:`.RectGrid`
   * - ``BoundedHexGrid``
     - :class:`.DataTile` on a :class:`.HexGrid`
   * - ``BoundedTriGrid``
     - :class:`.DataTile` on a :class:`.TriGrid`
   * - ``BoundedGrid``
     - :class:`.DataTile`



Rectangular grids
~~~~~~~~~~~~~~~~~

The old bounded rectangular grid was initialized from an array and bounds:

.. code-block:: python

    import numpy
    from gridkit import BoundedRectGrid

    data = numpy.arange(12).reshape(3, 4)
    bounds = (0, 0, 1, 1)

    grid = BoundedRectGrid(data, bounds=bounds, nodata_value=-1)

The native way to do this with a DataTile is:

.. code-block:: python

    import numpy
    from gridkit import Grid, Tile, DataTile

    data = numpy.arange(12).reshape(3, 4)
    grid = RectGrid(dx=1/4, dy=1/3)
    tile = Tile(grid, (0,0), 4, 3)
    data_tile = DataTile(tile, data, nodata_value=-1)

This is more verbose, so for non-rotated rectangular grids we made a shortcut with the
method :meth:`.DataTile.from_bounds_as_rect`, which uses the bounds in a similar way as the
BoundedRectGrid but returns a DataTile instead. This is not implemented for the other grid types.

.. code-block:: python

    import numpy
    from gridkit import DataTile

    data = numpy.arange(12).reshape(3, 4)
    bounds = (0, 0, 1, 1)

    data_tile = DataTile.from_bounds_as_rect(
        data,
        bounds=bounds,
        nodata_value=-1,
    )

The bounds describe the outer edges of the tile in ``(min_x, min_y, max_x, max_y)`` order.
Note that a numpy array is indexed in ``(y, x)`` order, but the bounds require ``(x,y)`` order.
The cell size is inferred from the data shape and the bounds.

The old constructor also accepted ``bounds=None``. In that case it used
``(0, 0, data.shape[1], data.shape[0])``, which gives square cells of size one.
To make that explicit with a DataTile, pass the bounds yourself:

.. code-block:: python

    data_tile = DataTile.from_bounds_as_rect(
        data,
        bounds=(0, 0, data.shape[1], data.shape[0]),
    )

If you already have a grid and want to place the data on a specific tile, you can use
:meth:`.Tile.to_data_tile`:

.. code-block:: python

    from gridkit import RectGrid, Tile

    grid = RectGrid(dx=1, dy=1)
    tile = Tile(grid, start_id=(0, 0), nx=data.shape[1], ny=data.shape[0])
    data_tile = tile.to_data_tile(data, nodata_value=-1)

To create a tile filled with a single value, use
:meth:`.Tile.to_data_tile_with_value`:

.. code-block:: python

    data_tile = tile.to_data_tile_with_value(123, nodata_value=-1)


Hexagonal grids
~~~~~~~~~~~~~~~

The old hexagonal bounded grid inferred the grid from the data shape and the
bounds:

.. code-block:: python

    from gridkit import BoundedHexGrid

    grid = BoundedHexGrid(
        data,
        bounds=bounds,
        orientation="pointy",
        crs=4326,
        nodata_value=-1,
    )

There is no ``DataTile.from_bounds_as_hex`` counterpart. The equivalent is to
define the :class:`.HexGrid` explicitly, create a :class:`.Tile` with the
required number of cells, and attach the data.

For the data array from the previous section, the default pointy bounded
hexagonal grid is equivalent to the following. The cell size is the spacing
between cell centroids in the horizontal direction and the tile dimensions are
the same as the numpy data shape:

.. code-block:: python

    from gridkit import HexGrid, Tile

    grid = HexGrid(
        size=2 / 3**0.5,
        orientation="pointy",
        crs=4326,
    )
    tile = Tile(grid, start_id=(0, 0), nx=data.shape[1], ny=data.shape[0])
    data_tile = tile.to_data_tile(data, nodata_value=-1)

For the default flat hexagonal grid, the roles of the axes are swapped in the
old bounded grid implementation. Pass the transposed data to the DataTile:

.. code-block:: python

    grid = HexGrid(size=1, orientation="flat", crs=4326)
    tile = Tile(grid, start_id=(0, 0), nx=data.shape[0], ny=data.shape[1])
    data_tile = tile.to_data_tile(data.T, nodata_value=-1)

.. note::

    The data of a flat hexagonal bounded grid was laid out with swapped axes
    compared to a DataTile on a flat :class:`.HexGrid`. That is why ``data.T``
    is used above. The DataTile's :meth:`.DataTile.to_numpy` will consequently
    return the transposed array relative to what the old bounded grid stored.

To initialize from both data and arbitrary bounds, the following helpers
reproduce the old ``BoundedHexGrid`` behavior, including the cell size and
offset inference:

.. code-block:: python

    import numpy
    from gridkit import HexGrid, Tile


    def _offset_from_bounds(bounds, dx, dy):
        offset_x = bounds[0] % dx
        offset_y = bounds[1] % dy
        offset_x = dx - offset_x if offset_x < 0 else offset_x
        offset_y = dy - offset_y if offset_y < 0 else offset_y
        return (
            0 if numpy.isclose(offset_x, dx) else offset_x,
            0 if numpy.isclose(offset_y, dy) else offset_y,
        )


    def hex_data_tile_from_bounds(
        data, bounds, orientation="pointy", crs=None, nodata_value=None
    ):
        min_x, min_y, max_x, max_y = bounds

        if orientation == "pointy":
            dx = (max_x - min_x) / data.shape[1]
            dy = (max_y - min_y) / data.shape[0]
            size = dx
            nx, ny = data.shape[1], data.shape[0]
            tile_data = data
        elif orientation == "flat":
            dx = (max_x - min_x) / data.shape[0]
            dy = (max_y - min_y) / data.shape[1]
            size = dy
            nx, ny = data.shape[0], data.shape[1]
            tile_data = data.T
        else:
            raise ValueError(f"Unsupported orientation: {orientation}")

        grid = HexGrid(
            size=size,
            orientation=orientation,
            offset=_offset_from_bounds(bounds, dx, dy),
            crs=crs,
        )
        if not grid.are_bounds_aligned(bounds):
            raise ValueError(
                f"The bounds {bounds} do not align with a {orientation} HexGrid"
            )

        start_id = grid.cell_at_point((min_x + dx / 2, min_y + dy / 2))
        tile = Tile(grid, start_id, nx=nx, ny=ny)
        return tile.to_data_tile(tile_data, nodata_value=nodata_value)

This allows the old initialization to be written as:

.. code-block:: python

    data_tile = hex_data_tile_from_bounds(
        data,
        bounds=bounds,
        orientation="pointy",
        crs=4326,
        nodata_value=-1,
    )


Triangular grids
~~~~~~~~~~~~~~~~

The old triangular bounded grid was initialized with:

.. code-block:: python

    from gridkit import BoundedTriGrid

    grid = BoundedTriGrid(
        data,
        bounds=bounds,
        orientation="flat",
        crs=4326,
        nodata_value=-1,
    )

For the default flat :class:`.TriGrid`, the equivalent is:

.. code-block:: python

    from gridkit import Tile, TriGrid

    grid = TriGrid(size=2, orientation="flat", crs=4326)
    tile = Tile(grid, start_id=(0, 0), nx=data.shape[1], ny=data.shape[0])
    data_tile = tile.to_data_tile(data, nodata_value=-1)

The following helper reproduces the old ``BoundedTriGrid`` initialization from
data and arbitrary bounds, using the ``_offset_from_bounds`` helper defined in
the hexagonal section above:

.. code-block:: python

    from gridkit import Tile, TriGrid


    def tri_data_tile_from_bounds(
        data, bounds, orientation="flat", crs=None, nodata_value=None
    ):
        min_x, min_y, max_x, max_y = bounds
        dx = (max_x - min_x) / data.shape[1]
        dy = (max_y - min_y) / data.shape[0]
        size = 2 * dx if orientation == "flat" else 2 * dy

        grid = TriGrid(
            size=size,
            orientation=orientation,
            offset=_offset_from_bounds(bounds, dx, dy),
            crs=crs,
        )
        if not grid.are_bounds_aligned(bounds):
            raise ValueError(
                f"The bounds {bounds} do not align with a {orientation} TriGrid"
            )

        if orientation == "flat":
            start_loc = (min_x + grid.dx, min_y + grid.dy / 3)
        else:
            start_loc = (min_x + grid.dx / 3, min_y + grid.dy)

        start_id = grid.cell_at_point(start_loc)
        tile = Tile(grid, start_id, nx=data.shape[1], ny=data.shape[0])
        return tile.to_data_tile(data, nodata_value=nodata_value)

The old initialization can then be replaced with:

.. code-block:: python

    data_tile = tri_data_tile_from_bounds(
        data,
        bounds=bounds,
        orientation="flat",
        crs=4326,
        nodata_value=-1,
    )


Initializing from an existing grid
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Grid.to_bounded`` has been removed. It is suggested to use one of the methods described above,
where it is common to pass the grid as one of the initialization arguments for the Tile.


Reading and writing rasters
---------------------------

Reading a raster now returns a :class:`.DataTile` directly:

.. code-block:: python

    from gridkit import raster_to_data_tile, read_raster, write_raster

    data_tile = read_raster("input.tiff")
    data_tile = raster_to_data_tile("input.tiff")  # alias of read_raster
    write_raster(data_tile, "output.tiff")

``read_geotiff`` has been removed; use :func:`.read_raster`.
:func:`.write_raster` only accepts :class:`.DataTile`, not a bounded grid.
The tile must be on an unrotated :class:`.RectGrid`.


Data and metadata
-----------------

Common bounded-grid attributes and their DataTile equivalents:

.. list-table::
   :header-rows: 1

   * - Bounded grid
     - DataTile
   * - ``grid.data``
     - ``data_tile.to_numpy()``
   * - ``grid.data[...] = value``
     - ``data_tile[...] = value`` or ``data_tile.update(data=...)``
   * - ``grid.bounds``
     - derive from ``data_tile.corners()``
   * - ``grid.corners`` (property)
     - ``data_tile.corners()`` (method)
   * - ``grid.width`` / ``grid.height``
     - ``data_tile.nx`` / ``data_tile.ny``
   * - ``grid.nr_cells`` (rectangle)
     - ``data_tile.nx * data_tile.ny``
   * - ``grid.cellsize``
     - ``(data_tile.get_grid().dx, data_tile.get_grid().dy)``
   * - ``grid.dtype``
     - ``data_tile.dtype``
   * - ``grid.mpl_extent``
     - ``data_tile.mpl_extent``
   * - ``grid.indices``
     - ``data_tile.indices``

.. note::

    :meth:`.DataTile.to_numpy` returns a copy. Modifying the returned array
    does not modify the DataTile. Use ``data_tile[...] = value`` or
    :meth:`.DataTile.update` instead.

There is no ``bounds`` property on a Tile or DataTile. To obtain the same tuple
as the old ``.bounds``:

.. code-block:: python

    def tile_bounds(tile):
        corners = tile.corners()
        return (
            corners[:, 0].min(),
            corners[:, 1].min(),
            corners[:, 0].max(),
            corners[:, 1].max(),
        )


Grid operations
---------------

A DataTile is not a grid. Methods that describe the infinite grid are available
on the grid returned by :meth:`.Tile.get_grid`:

.. code-block:: python

    grid = data_tile.get_grid()

    cell_id = grid.cell_at_point((x, y))
    ids = grid.cells_in_bounds(bounds)
    neighbours = grid.neighbours(data_tile.indices)
    cell_geometries = grid.intersect_geometries(geometries)
    aligned_bounds = grid.align_bounds(bounds)

Data-related operations remain available on the DataTile itself:
:meth:`.DataTile.value`, :meth:`.Tile.centroid`,
:meth:`.Tile.to_shapely`, :meth:`.DataTile.crop`,
:meth:`.DataTile.interpolate`, :meth:`.DataTile.resample`,
:meth:`.DataTile.to_crs` and :meth:`.DataTile.intersects`.


Indices and values
------------------

The old numpy-id conversion methods are replaced by tile-id conversion methods.
Note that tile ids follow the numpy ``(y, x)`` convention and start at the
top-left of the tile, while grid ids are ``(x, y)``:

.. code-block:: python

    from gridkit import GridIndex

    grid_id = GridIndex([[1, 2]])

    # Old: convert to numpy indices to index the data array
    # numpy_id = grid.grid_id_to_numpy_id(grid_id)

    # New: convert to tile ids and index the DataTile
    tile_id = data_tile.grid_id_to_tile_id(grid_id)
    value = data_tile[tile_id]

    # The inverse conversion
    grid_id = data_tile.tile_id_to_grid_id(tile_id)

To read values at grid ids without converting them first, use
:meth:`.DataTile.value`:

.. code-block:: python

    value = data_tile.value(grid_id)


Cropping
--------

:meth:`.DataTile.crop` takes a :class:`.Tile`, not bounds. For a rectangular
grid, a tile can be constructed from the cells inside the bounds:

.. code-block:: python

    grid = data_tile.get_grid()
    bounds = grid.align_bounds((min_x, min_y, max_x, max_y), mode="contract")
    ids, (ny, nx) = grid.cells_in_bounds(bounds, return_cell_count=True)

    crop_tile = Tile(grid, start_id=ids.index[-1, 0], nx=nx, ny=ny)
    cropped = data_tile.crop(crop_tile)

The old ``bounds_crs`` argument had no direct replacement. Transform the bounds
to the CRS of the grid before constructing the tile:

.. code-block:: python

    from pyproj import CRS, Transformer

    transformer = Transformer.from_crs(bounds_crs, grid.crs, always_xy=True)
    bounds = transformer.transform_bounds(*bounds)

The old ``buffer_cells`` argument also has no direct replacement. Extend the
bounds by the required number of cell sizes before constructing the crop tile.


Assigning values
----------------

The old ``assign`` method has no direct replacement. Select the target cells and
use DataTile item assignment instead:

.. code-block:: python

    grid = data_tile.get_grid()
    bounds = grid.align_bounds((min_x, min_y, max_x, max_y), mode="contract")
    ids = grid.cells_in_bounds(bounds)

    data_tile[ids] = value

    # For an array of values, flatten both the ids and the values
    data_tile[ids.ravel()] = values.ravel()


Resampling, interpolation and CRS
---------------------------------

These operations keep their familiar names on :class:`.DataTile`:

.. code-block:: python

    sampled = data_tile.interpolate(points, method="bilinear")
    resampled = data_tile.resample(new_grid, method="nearest")
    transformed = data_tile.to_crs(4326, resample_method="nearest")

:meth:`.DataTile.resample` can also take a :class:`.Tile` as the alignment
target, in which case the result is sampled exactly on that tile:

.. code-block:: python

    target_tile = Tile(HexGrid(size=10), (0, 0), 20, 15)
    resampled = data_tile.resample(target_tile, method="nearest")

The old bounded-grid ``anchor`` method is replaced by anchoring the grid and
resampling the data onto the new grid:

.. code-block:: python

    new_grid = data_tile.get_grid().anchor(target_loc, cell_element="centroid")
    data_tile = data_tile.resample(new_grid, method="nearest")


Nodata
------

``grid.nodata()`` is replaced by the :attr:`.DataTile.nodata_cells` property, or
by :meth:`.DataTile.is_nodata`:

.. code-block:: python

    nodata_ids = data_tile.nodata_cells
    is_nodata = data_tile.is_nodata(data_tile.to_numpy())

``interp_nodata`` has no direct DataTile replacement. It can be reproduced by
interpolating over the nodata cells and writing the result back with
:meth:`.DataTile.update`:

.. code-block:: python

    from scipy.interpolate import griddata

    data = data_tile.to_numpy()
    nodata_mask = data_tile.is_nodata(data).ravel()
    centroids = data_tile.centroid().reshape(-1, 2)

    filled = griddata(
        centroids[~nodata_mask],
        data.ravel()[~nodata_mask],
        centroids[nodata_mask],
        method="linear",
    )
    data.ravel()[nodata_mask] = filled
    data_tile = data_tile.update(data=data)


Arithmetic and statistics
-------------------------

Arithmetic with scalars and supported DataTile operations works as before:

.. code-block:: python

    result = data_tile + 1
    result = data_tile * 2
    result = data_tile / 2

The reductions ``min()``, ``max()``, ``mean()``, ``sum()``, ``median()``,
``std()`` and ``percentile()`` are available on :class:`.DataTile`.

The following bounded-grid operations do not have a direct DataTile equivalent:

- ``argmin`` and ``argmax``. Use ``numpy.argmin``/``numpy.argmax`` on
  ``data_tile.to_numpy()`` and convert the numpy index with
  :meth:`.Tile.tile_id_to_grid_id`.
- The ``%`` and ``//`` operators. Apply these to ``data_tile.to_numpy()`` and
  create a new DataTile with :meth:`.DataTile.update`.
- Comparisons between two DataTiles. Compare their numpy arrays instead.
  Comparisons with a scalar return a :class:`.GridIndex` mask.

The aggregation functions now accept :class:`.Tile` and :class:`.DataTile`
objects:

.. code-block:: python

    import gridkit

    combined_count = gridkit.count([tile1, tile2])
    combined_sum = gridkit.sum([tile1, tile2])
    combined_mean = gridkit.mean([tile1, tile2])

The ``total_bounds`` function has been removed. Compute it from the tile
corners instead:

.. code-block:: python

    import numpy


    def total_bounds(tiles):
        corners = numpy.concatenate([tile.corners() for tile in tiles])
        return (
            corners[:, 0].min(),
            corners[:, 1].min(),
            corners[:, 0].max(),
            corners[:, 1].max(),
        )


Still without a direct equivalent
---------------------------------

The following bounded-grid functionality has no dedicated DataTile method yet:

- ``assign`` for assigning to a bounds region.
- ``interp_nodata``.
- ``anchor`` on the data object itself; anchor the grid and resample instead.
- ``argmin`` and ``argmax``.
- The ``%`` and ``//`` operators.
- Element-wise comparisons between two DataTiles.
- ``lon`` and ``lat`` attributes.
- ``bounds``, ``nr_cells`` and ``cellsize`` properties.
- Cropping directly by bounds, with ``bounds_crs`` or ``buffer_cells``.
