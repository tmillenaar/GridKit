.. _release_notes:

Release notes
=============

This is the changelog, showing the evolution of GridKit over time.


Version 2.0.0 (December 13, 2026)
---------------------------------
Breaking changes
 - Bounded grids have been removed. ``BoundedGrid``, ``BoundedRectGrid``,
   ``BoundedHexGrid`` and ``BoundedTriGrid`` are replaced by :class:`.DataTile`.
   The main limitation was that bounded grids did not handle rotation well.
   The DataTile implementation was meant to serve as a more generic way to
   represent tiles of data, also allowing for rotations. We have had the
   two implementations side by side for a while, but now it is time to retire
   the bounded grids in order to simplify this package. That way we won't have
   to support two different implementations that solve a similar purpose.
   Create data tiles with :meth:`.Tile.to_data_tile`,
   :meth:`.Tile.to_data_tile_with_value`,
   :meth:`.DataTile.from_bounds_as_rect` (rectangular grids only), or
   :meth:`.DataTile.from_interpolated_points`. Use :meth:`.Tile.get_grid` for
   grid-level operations that are not exposed on the tile itself. See the
   :doc:`migration_guide` for examples.
 - Accessing or assigning the ``grid`` attribute on a :class:`.Tile` or
   :class:`.DataTile` now raises a ``RuntimeError``. In v1.1.0 this was
   deprecated but still allowed. Use :meth:`.Tile.get_grid` to obtain a copy
   of the grid, :meth:`.Tile.update` to replace it on a Tile, or
   :meth:`.DataTile.resample` to move data to a new grid on a DataTile.
 - :meth:`.RectGrid.relative_neighbours` now takes ``index`` as its first
   argument to be consistent with the other grid types. In v1.1.0 it was the
   last argument. It remains optional because the relative neighbours of a
   rectangular grid do not depend on the index; ``None`` is treated as
   ``[[0, 0]]``.
 - The deprecated ``shape`` keyword argument of :class:`.HexGrid`, the
   ``HexGrid.update`` keyword argument, and the ``HexGrid.shape`` property
   have been removed. Use ``orientation`` instead.
 - The deprecated ``as_multipolygon`` argument of :meth:`.BaseGrid.to_shapely`
   and :meth:`.Tile.to_shapely` has been removed. These methods always return
   a Shapely geometry; call ``.geoms`` on a ``MultiPolygon`` for an iterable.
 - The deprecated ``GridIndex._1d_view`` property and ``index._nd_view``
   function have been removed. Use :attr:`.GridIndex.index_1d` and
   :meth:`.GridIndex.from_index_1d` instead.
 - :func:`.read_raster` now returns a :class:`.DataTile` instead of a
   ``BoundedRectGrid``. :func:`.raster_to_data_tile` is now an alias for
   :func:`.read_raster`, and the deprecated ``read_geotiff`` has been removed.
   The ``border_buffer`` argument is now interpreted in the units of the
   supplied bounds/CRS rather than in pixels.
 - :func:`.write_raster` now only accepts :class:`.DataTile`; writing bounded
   grids is no longer supported.
 - :func:`.count`, :func:`.sum` and :func:`.mean` no longer work with
   ``BoundedGrid`` either.
 - :meth:`.BaseGrid.interp_from_points` now returns a :class:`.DataTile`.
   The resulting tile covers the cells containing the supplied points.
 - ``Grid.to_bounded`` has been removed from :class:`.RectGrid`,
   :class:`.HexGrid` and :class:`.TriGrid`. Use
   :meth:`.DataTile.from_bounds_as_rect` for rectangular grids, or create a
   :class:`.Tile` and call :meth:`.Tile.to_data_tile` or
   :meth:`.Tile.to_data_tile_with_value`. The ``total_bounds`` function has
   also been removed; use the tile's :meth:`.Tile.corners` instead.
 - :class:`.DataTile` does not expose all bounded-grid attributes directly:
   use :meth:`.DataTile.to_numpy` instead of ``.data``, and use
   ``data_tile[...] = ...`` or :meth:`.DataTile.update` to modify values since
   :meth:`.DataTile.to_numpy` returns a copy. Derive bounds from
   :meth:`.Tile.corners`; there is no ``.bounds``, ``.width``, ``.height``,
   ``.nr_cells`` or ``.cellsize`` on a DataTile. Use ``nx``/``ny``,
   ``nx * ny`` and ``get_grid().dx``/``dy`` instead. ``.corners`` is a method
   on Tile and DataTile, not a property.
 - :meth:`.DataTile.crop` now takes a :class:`.Tile`; the bounded-grid
   ``bounds_crs`` and ``buffer_cells`` arguments are not supported.

Features
 - :func:`.read_raster` now supports selecting a band with ``band=``.

Fixes
 - Fixed an undefined variable in the error message of :meth:`.Tile.update`.
 - :meth:`.BaseGrid.neighbours` and
   :meth:`.BaseGrid.relative_neighbours` now reject ``depth < 1`` with a
   ``ValueError`` and preserve the leading dimensions of ND index input.

Examples
 - Updated the Game of Life, hexagonal automata, geometry intersection,
   resampling, interpolation, aggregation and grid-definition examples to use
   :class:`.DataTile` and :class:`.Tile` instead of bounded grids, and to use
   ``orientation`` instead of ``shape``.


Version 1.1.0 (December 1, 2026)
--------------------------------
Features
 - Added :meth:`.Tile.sample_nearest_from`, :meth:`.Tile.sample_bilinear_from` and
   :meth:`.Tile.sample_inverse_distance_from` to sample a :class:`.DataTile` at
   another tile's cell centroids. This allows for easy data sampling of tiles with a
   different resolution, cell shape or rotation.
 - Added :meth:`.Tile.upscale` and :meth:`.Tile.downscale` to subdivide or merge
   cells while preserving the tile bounds and rotation. The corresponding methods
   on :class:`.DataTile` raise an error because changing the tile dimensions would
   require the data to be resampled.
 - Added :meth:`.Tile.update` to create a modified copy of a tile. The
   ``start_id``, ``nx`` and ``ny`` attributes are now writable as well.
 - :meth:`.Tile.intersects` now compares the world-space bounds of the tiles
   instead of the tile ids. This allows for intersections of tiles with different grids.
 - Grid and :class:`.Tile` equality now compares the grid or tile attributes (cell
   size, offset, rotation, orientation and tile geometry) instead of object
   identity. In v1.0.1, two separately constructed but otherwise identical grids
   or tiles compared unequal because identity was compared; now they compare
   equal. Hashes are based on the same attributes, so equal grids and tiles also
   have equal hashes. The CRS is not included in equality or hashing. Equality
   uses a floating-point tolerance while hashing uses the exact stored values, and
   grids and tiles are mutable; do not modify them while they are used as
   dictionary keys or set members. :class:`.DataTile` keeps its existing
   element-wise comparison behavior.

Performance
 - Native parallelism with Rust's Rayon crate. Operations on large arrays of cells
   or points are split over multiple CPU cores, without the limitations of Python's
   GIL. The order of the returned elements is preserved, so results are identical to
   single-threaded execution. The number of worker threads can be inspected and
   changed with :func:`.get_num_threads` and :func:`.set_num_threads`. By default
   GridKit uses one thread for each CPU core on the host.
 - Skip rotation computations when the grid rotation is zero.
 - Optimized the hot loops and reduced temporary allocations for cell corner,
   centroid, point and neighbourhood queries.

Fixes
 - :func:`.plot_polygons` now respects an explicitly supplied ``vmax`` instead of
   normalizing by the maximum data value. This changes the rendered colors of plots
   that pass both ``vmin`` and ``vmax``.
 - :meth:`.Tile.overlap` now verifies that both tiles live on the same grid.
 - Fixed synchronization issues between a tile's public grid, its geometry and the
   methods that use it. Changes to a tile's grid are now reflected by its corners,
   centroids and other cell queries.
 - Fixed dtype handling in :func:`.sum_data_tiles` and :func:`.average_data_tiles`.
 - :attr:`.TriGrid.definition` now includes ``orientation``, so a TriGrid can be
   reconstructed correctly from its definition.
 - :meth:`.TriGrid.relative_neighbours` no longer has a default argument of None,
   which would result in an error when used.

Future deprecations

GridKit deprecation warnings use Python's ``warnings`` module and can be caught with
``warnings.catch_warnings()``. Once the warnings have been reviewed they can be turned
off for the rest of the session with :func:`.set_deprecation_warnings` (``False`` turns
them off, ``None`` restores the default) or by setting the environment variable
``GRIDKIT_DEPRECATION_WARNINGS=0``. :func:`.get_deprecation_warnings` returns whether
they are currently enabled.

 - The bounded grid classes ``BoundedGrid``, ``BoundedRectGrid``, ``BoundedHexGrid`` and
   ``BoundedTriGrid`` are deprecated and will be removed in v2.0.0. Instantiating any of
   them emits a ``DeprecationWarning``. Use :class:`.DataTile` instead. For rectangular
   grids, :meth:`.DataTile.from_bounds_as_rect` is a direct replacement for
   ``BoundedRectGrid``; for all grid types, create a :class:`.Tile` and call
   :meth:`.Tile.to_data_tile` or :meth:`.Tile.to_data_tile_with_value`, or use
   :meth:`.DataTile.from_interpolated_points`.
 - Methods on the bounded grids that have a clear :class:`.DataTile` or :class:`.Tile`
   successor emit a ``DeprecationWarning`` that names the replacement:

    - ``.crop()`` -> :meth:`.DataTile.crop`
    - ``.resample()`` -> :meth:`.DataTile.resample`
    - ``.interpolate()`` -> :meth:`.DataTile.interpolate`
    - ``.value()`` -> :meth:`.DataTile.value`
    - ``.to_crs()`` -> :meth:`.DataTile.to_crs`
    - ``.percentile()`` -> :meth:`.DataTile.percentile`
    - ``.nodata()`` -> :attr:`.DataTile.nodata_cells` or :meth:`.DataTile.is_nodata`
    - ``.grid_id_to_numpy_id()`` -> :meth:`.Tile.grid_id_to_tile_id`
    - ``.numpy_id_to_grid_id()`` -> :meth:`.Tile.tile_id_to_grid_id`
    - ``.anchor()`` -> anchor the grid with :meth:`.BaseGrid.anchor` and resample with :meth:`.DataTile.resample`.

   Methods without a direct replacement, such as ``.assign()``
   and ``.interp_nodata()``, will be removed together with the bounded grids; the
   deprecation warning on initialization already covers them.
 - The following functions related to bounded grids are deprecated and will be removed in
   v2.0.0: ``total_bounds``, ``read_geotiff`` (use :func:`.raster_to_data_tile`),
   ``RectGrid.to_bounded``, ``HexGrid.to_bounded`` and ``TriGrid.to_bounded``
   (use :meth:`.DataTile.from_bounds_as_rect` or :meth:`.Tile.to_data_tile`). In v2.0.0
   :func:`.read_raster` will return a :class:`.DataTile`, :func:`.write_raster` will no longer
   accept bounded grids, :func:`.count`, :func:`.sum` and :func:`.mean` will no longer accept
   them, and :meth:`.BaseGrid.interp_from_points` will return a :class:`.DataTile`.
 - Accessing or assigning the ``grid`` attribute on a :class:`.Tile` or
   :class:`.DataTile` is deprecated and emits a ``DeprecationWarning``. The
   attribute remains usable in v1.1.0, and assigning to it is no longer silently
   ignored, but direct access and assignment will raise an error in v2.0.0. Use
   :meth:`.Tile.get_grid` to obtain a copy of the grid, :meth:`.Tile.update` to
   replace it on a Tile, or :meth:`.DataTile.resample` to move data to a new grid
   on a DataTile.
 - Method :meth:`.RectGrid.relative_neighbours` has an index argument as the last
   argument, whereas other grid types have it as the first argument. This will
   be moved to the front to match the other grid types, but it will remain optional
   for the rect-grid, as it does not actually matter for rect-grids, the relative
   neighbours are the same regardless of index. This is just to have a consistent
   API with the other grid types where this does matter.

Examples
 - Added an example script demonstrating sampling DataTiles with other tiles.
 - Updated the Dask aggregation example to comply with newer Dask versions by
   rebuilding the grid from serializable definition values inside each partition.
 - Updated several example scripts to use :meth:`.Tile.get_grid` instead of the
   deprecated ``grid`` attribute.


Version 1.0.1 (July 9, 2025)
----------------------------
Fixes
 -  Fix :meth:`.Tile.intersects` not properly evaluating the bottom of the tile


Version 1.0.0 (June 29, 2025)
-----------------------------

This is the first major release of GridKit!
It contains several breaking changes, one of the most notable is the re-definition of the origin and cell size of the TriGrid.
If you are having trouble migrating, maybe you can take some inspiration from comparing
`v0.14.1 examples <https://tmillenaar.github.io/GridKit/versions/v0.14.1/example_gallery/index.html>`_ to
`v1.0.0 examples <https://tmillenaar.github.io/GridKit/versions/v1.0.0/example_gallery/index.html>`_.

Features
 - Introduce DataTile class to replace BoundedGrid because of their ability to represent rotated Tiles
 - :func:`.count`, :func:`.sum` and :func:`.mean` now also apply to data tiles
 - TriGrid orign moved and size definition halved to better match the RectGrid and HexGrid, see https://github.com/tmillenaar/GridKit/issues/94
 - Provide a flat and pointy version of TriGrid
 - Fix offset having to be specified in (y,x) if for 'flat' HexGrids, now (x,y)
 - Add set_zoom_to_bounds option to :func:`.doc_utils.plot_polygons` to allow to turn it off
 - Add :func:`.io.raster_to_data_tile` for reading raster files as DataTiles
 - Allow :func:`.io.write_raster` to write both ``BoundedRectGrid`` as well as :class:`.DataTile`,
   as long as the Data Tile is on a :class:`.RectGrid`

Fixes
 - adjust example :ref:`flower_of_life.py <example flower of life>` to work with shapely 2.1.0
 - properly raise error if :meth:`.BaseGrid.align_bounds` or :meth:`.BaseGrid.are_bounds_aligned` is called on a rotated grid.
   Before this just gave unreliable results.

Deprecations
 - Drop support for python 3.9
 - Remove 'filled' keyword argument from :func:`gridkit.doc_utils.plot_polygons` in favor of 'fill'

Future Deprecations
 - All bounded grids (i.e. ``BoundedTriGrid``, ``BoundedRectGrid`` and ``BoundedHexGrid``) will be deprecated
   in a future update. Defining an area by it's bounds becomes very ambiguous when the grid is rotated.
   DataTiles will fill this same role and do allow for rotation because they are defined by an origin and a width and a heigt.
   This turns out to work in more scenarios. Since the DataTile uses composition over inheritence whereas the bounded grids
   used inheritence it can take some getting used to. To get a feel for the difference, compare examples in the
   [Example Gallery](https://tmillenaar.github.io/GridKit/example_gallery/index.html) from v1.0.0 or greater
   (using DataTiles) with the same examples from v0.14.1 or before using bounded grids.
 - Remove as_multipolygon argument from :meth:`.BaseGrid.to_shapely()` and always return a Shapely object.
   The user can call `.geoms` on the Shapely object to get an iterable.
   Reason: the to_shapely() function always created a Shapely object and then called .geoms on
   it if as_multipolygon was set to False. This was implicit and one might assume that
   this saves the creation of a Shapely object hence being more performant. This was removed
   to make this more explicit since now the user has to call .geoms for themselves if they want
   an iterable.

Documentation
 - The documentation is now published for historical versions, as well as the nightly 'dev' version.
   There is a drop-down in the bottom left where a version can be selected.
 - Updated the :ref:`contributing guide <contributing>` to reflect the changes in building the documentation
 - Replace usages to bounded grids in examples with data tiles
 - Add example :ref:`game_of_life.py <example game of life>` which shows the famous Conway's game of life.
 - Add example :ref:`hexagonal_automata.py <example hexagonal automata>` which shows cellular automata on an hexahonal grid.

Misc
 - Moved :meth:`.BaseGrid.anchor` to Rust
 - Remove DeprecationWarning for flat HexGrids, turns out they are useful in data tiles and bounded grid contexts

Version 0.14.1 (December 25, 2024)
----------------------------------
Features
 - Add arguments ``location`` and ``adjust_rotation`` to :meth:`.TriGrid.to_crs`, :meth:`.RectGrid.to_crs` and :meth:`.HexGrid.to_crs` for more accurate conversions.

Misc
 - Build using python3.9 because for 3.8 the geopandas/fiona documentation dependency installs incompatible versions

Version 0.14.0 (August 11, 2024)
--------------------------------
Featrures
 - A new :class:`.Tile` class that references a set of cells and has some convenience methods
   that describe the tile, such as :attr:`.Tile.indices` and :attr:`.Tile.corners`.
   This class is takes a similar role to the :meth:`.BaseGrid.cells_in_bounds` method,
   but is able to work with rotated grids. The intent is that in the long run a DataTile
   will replace the BoundedGrid for this reason.

Documentation
 - Add example :ref:`tiles.py <example tiles>` which explains the usage of the new :class:`.Tile` class.
 - Use more neighbours in example :ref:`flower_of_life.py <example flower of life>` since the final flower
   was missing some circles in the bottom left.

Misc
 - Rename the PyO3 classes PyTriGrid, PyRectGrid and PyHexGrid to PyO3TriGrid, PyO3RectGrid and PyO3HexGrid, respectively.
   This is done to avoid confusion. From the Rust perspective these represent Python classes but from the Python perspective
   these represent Rust classes. PyO3 seems to be less ambiguous for it makes sense from both perspectives.

Version 0.13.0 (July 10, 2024)
------------------------------
Features
 - Option to initialize grid using ``side_length`` instead of ``size`` or ``area``

Fixes
 - Comparisson operators for :class:`.GridIndex` now also work when comparing to non-grid index classes.
   For example ``GridIndex([1,2]) == (1,2)`` will result in ``True``.
   By extension, ``(1,2) in GridIndex([[1,2], [0,0]])`` now also works as expected.

Documentation
 - Add example :ref:`flower_of_life.py <example flower of life>`

Version 0.12.1 (Jun 17, 2024)
-----------------------------

Misc
 - Make compatible with numpy v2.0.0 while remaining compatible with earlier versions

Version 0.12.0 (May 10, 2024)
-----------------------------

Featrures
 - Create a new grid with a smaller gridsize that fits perfectily inside the orignal grid using :meth:`.TriGrid.subdivide`, :meth:`.RectGrid.subdivide` or :meth:`.HexGrid.subdivide`

Documentation
 - Add tip to :ref:`triangles_in_hexes.py <example triangles in hexes>` hinting to the use of the new ``subdivide`` and ``anchor`` methods.

Version 0.11.1 (June 01, 2024)
------------------------------

Features
 - Add method ``anchor`` to Bounded Grids (grids with data) that resamples the data after shifting, see ``BoundedTriGrid.anchor``, ``BoundedRectGrid.anchor`` and ``BoundedHexGrid.anchor``
 - Shift nearby corner to specified location using ``cell_element="corner"`` in :meth:`.BaseGrid.anchor` and their bounded equavalents mentioned above
 - Add an easy method to access all important paramers defining the grid: :meth:`.BaseGrid.definition`

Version 0.11.0 (May 29, 2024)
------------------------------
.. _release notes v0_11_0:


Features
 - Easier shifting of grids using :meth:`.BaseGrid.anchor`

Fixes
 - Fix issue in HexGrid where offsets were incorrectly applied when the supplied offsets were not between 0:cell size
 - Fix 'flat' HexGrids rotating in the other direction
 - Fix error regarding the datatype when supplying the offset for a TriGrid as a non-tuple iterable such as a list or numpy array
 - Fix :meth:`.HexGrid.cell_at_point` not properly taking x-offset into account
 - Fix issue where the offset would flip for 'flat' HexGrids when using the offset setter but not when calling `grid.update(offset=new_offset)`

Documentation
 - Simplify centering of grids in examples :ref:`selecting_cells.py <example selecting cells>`, :ref:`rotation_animation.py <example rotated animation>` and :ref:`rotation_animation.py <example hexagon grids>`

Deprecations
 - 'flat' ``shape`` for HexGrid will be deprecated in favor of ``rotation`` in v1.0.0. A warning will be raised on class initiation.

Known Issues
 - The implementation of 'flat' HexGrids is done by swapping the x and y axes compared to a 'pointy' grid.
   With this release, several issues related to the offset were fixed, but this implementation aspect now leaks into the offset.
   This means the user might specify an offset of (0,1) and expect a shift of 1 in the y-axis but the shift occurs in the x-axis.
   Since 'flat' HexGrids will be deprecated in release v1.0.0, fixing this is not worth the effort, meaning this leaky abstraction will be deliberately ignored.

Version 0.10.0 (April 21, 2024)
-------------------------------
Features
 - Add :meth:`.GridIndex.sort`
 - Allow plotting of RGB(A) values in :func:`.doc_utils.plot_polygons`
 - Improve performance of :func:`.doc_utils.plot_polygons`
 - Improve performance of initializing a new :class:`.GridIndex` if the supplied indices are already in an appropriate numpy integer ndarray.

Fixes
 - Fix incorrect :meth:`.HexGrid.relative_neighbours` and by extension :meth:`.BaseGrid.neighbours` for :class:`.HexGrid` when supplying multiple grid indices at a time

Documentation
 - Add example :ref:`2d_diff_hex_anim.py <example diffusion>`

Version 0.9.2 (April 03, 2024)
------------------------------
Features
 - Add new initialization argument ``area`` to :class:`.TriGrid`, :class:`.RectGrid` and :class:`.HexGrid` for specifying the cell area of the grid
 - Add new property :meth:`.BaseGrid.area`
 - Add ``shape`` to :class:`.RectGrid` to further unify the class API between the three grid types

Fixes
 - Prevent passing rotation argument to Bounded grids, which were not designed with rotation in mind because that breaks the tiling.

Documentation
 - Update example :ref:`resampling.py <example resampling>`
 - Improve docstrings about initialization of :class:`.TriGrid`, :class:`.RectGrid` and :class:`.HexGrid`

Version 0.9.1 (March 17, 2024)
------------------------------
Features
 - Change the following attributes using a setter: ``rotation``, ``offset`` and (``size`` for :class:`.TriGrid` and :class:`.HexGrid`) or (``dx`` and ``dy`` for :class:`.RectGrid`)
 - Add :meth:`.BaseGrid.cell_height` and :meth:`.BaseGrid.cell_width`
 - Add :meth:`.BaseGrid.update` method for easily making small changes to grid specs

Fixes
 - ``offset`` is now properly taken into account for :meth:`.HexGrid.cell_at_point`
 - Less restrictive offsets by limiting offset for all grids with :meth:`.BaseGrid.cell_height` and :meth:`.BaseGrid.cell_width` instead of dx and dy.
 - Rotation of "flat" :class:`.HexGrid` is no longer in the opposite direction (was clockwise)

Documentation
 - Add example :ref:`rotation_animation.py <example rotated animation>`.

Version 0.9.0 (March 10, 2024)
------------------------------
Features
 - Rotation for :class:`.TriGrid`, :class:`.RectGrid` and :class:`.HexGrid`
     - Note: not for the bounded versions

Fixes:
 - Fixed :meth:`.RectGrid.cells_near_point` returning incorrect cells for negative points

Documentation
 - Add example :ref:`rotated_grids.py <example rotated grids>`.

Version 0.8.0 (March 03, 2024)
------------------------------
Fixes
 - Return :class:`.GridIndex` from :meth:`.HexGrid.cells_near_point`
 - Align return shape of index :meth:`.RectGrid.cells_near_point` with those of :meth:`.TriGrid.cells_near_point` and :meth:`.HexGrid.cells_near_point` (!API change)
 - Allow multi-dimensional input and returns form method `cells_near_point` on the three grid types

Misc
 - Move the following methods to Rust:

     - :meth:`.RectGrid.cells_near_point`
     - :meth:`.HexGrid.cells_near_point`


Version 0.7.3 (February 25, 2024)
---------------------------------
Fixes
 - Properly handle negative offsets in Rust grid classes

Misc
 - Move the following methods to Rust:

     - :meth:`.RectGrid.centroid`
     - :meth:`.RectGrid.cell_at_point`
     - :meth:`.RectGrid.cell_corners`
     - :meth:`.HexGrid.centroid`
     - :meth:`.HexGrid.cell_at_point`
     - :meth:`.HexGrid.cell_corners`

    This is done in preparation of rotation of un-bounded grids and provides a minor speedup.

Version 0.7.2 (February 18, 2024)
---------------------------------
Features
 - Replace ``GridIndex._1d_view`` with :meth:`.GridIndex.index_1d`, which is an int64 instead of a custom data type.
 - Replace ``index._nd_view`` with :meth:`.GridIndex.from_index_1d`

Fixes
 - Remove redundant array allocation in :meth:`.TriGrid.cells_in_bounds`

Documentation
 - Remove ``dask_geopandas`` dependency in example :ref:`aggregate_dask.py <example aggregate_dask>`. Use :meth:`.GridIndex.index_1d` instead.
 - Use numpy array :meth:`.GridIndex.index_1d` in example :ref:`aggregate.py <example aggregate>` instead of a python list of :class:`.GridIndex` objects.

Version 0.7.1 (February 11, 2024)
---------------------------------
Fixes
 - Remove allocation of unused array

Documentation
 - Add building of Rust binary to the :ref:`contributing guide <contributing>`

Misc
 - Improve performance of :meth:`.BaseGrid.to_shapely`

Version 0.7.0 (February 04, 2024)
---------------------------------
Features
 - Add ``BoundedTriGrid``
 - Improved performance of linear resampling for ``BoundedHexGrid``
 - "inverse_distance" interpolation method for ``BoundedGrid.resample`` and ``BoundedGrid.interpolate``

Fixes
 - Fixed incorrect cell returned for points in :meth:`.TriGrid.cell_at_point` near the cell edge
 - Allow for nd input in :meth:`.TriGrid.cell_at_point`


Version 0.6.0 (January 07, 2024)
--------------------------------
Features
 - Add :class:`.TriGrid` (Only base variant, BoundedTriGrid is yet to come)

Fixes
 - :meth:`.BaseGrid.to_shapely` now properly handles ND input
 - :meth:`.HexGrid.relative_neighbours` now properly handles ND input

Documentation
 - Add example :ref:`triangles_in_hexes.py <example triangles in hexes>`
 - :func:`.doc_utils.plot_polygons` used in examples now plots both lines and filled polygons

Misc
 - Add Rust bindings using the maturin package
 - Renamed the test rasters used in example :ref:`ndvi.py <example ndvi>` because Windows failed on special characters in the name
 - Put index as first argument instead of second in :meth:`.HexGrid.relative_neighbours`

CICD
 - Retire setup.py in favour of pyproject.toml
 - Build package using maturin
 - Test deploy for linux, macos and windows before uploading the sdist to PyPi

Version 0.5.1 (October 08, 2023)
--------------------------------
Fixes
 - :meth:`.BaseGrid.to_shapely()` now returns single Polygon if a single GridIndex was supplied

Documentation
 - Add example :ref:`aggregate_dask.py <example aggregate_dask>`

Version 0.5.0 (October 01, 2023)
--------------------------------
Features
 - Make return argument `shape` optional in :meth:`.BaseGrid.cells_in_bounds` by adding the `return_cell_shape` argument (default False)
 - Structure the :class:`.GridIndex` returned by :meth:`.BaseGrid.cells_in_bounds` in the shape of the grid (2D)
 - Now the return shape of :meth:`.BaseGrid.to_shapely` is the same as the input shape of the `index` argument (if `as_multipolygon` is `False`)
 - Allow ``BoundedRectGrid.centroid`` to be called without specifying the `index` argument, use the cells in it's bounds by default
 - Better error when `index` is not supplied to `centroid` method on grids that are not bounded

Misc
 - Remove placeholder methods that no longer fit the curent API
 - Add tests for :meth:`.BaseGrid.to_shapely`
 - Add tests for :meth:`.BaseGrid.cell_corners`

Version 0.4.8 (September 18, 2023)
----------------------------------
Features
 - Add methods ``RectGrid.to_bounded`` and ``HexGrid.to_bounded`` to turn an infinite grid into a bounded grid.

Version 0.4.7 (September 10, 2023)
----------------------------------
Features
 - :meth:`~gridkit.index.concat` for combining :class:`.GridIndex` objects

Documentation
 - Fixed problems related to slicing 'flat' ``BoundedHexGrid`` objects
 - Swap formerly incorrect ``BoundedHexGrid.height`` and ``BoundedHexGrid.width`` for 'flat' ``BoundedHexGrid`` objects
 - Fixed nesting issue in menu navigation
 - Add colorbars to example :ref:`partial_overlap.py <example partial overlap>`
 - Simplify example :ref:`elevation_distribution_per_landcover.py <example elevation distribution landcover>`

Misc
 - Add basic tests for statistical functions :func:`~gridkit._statistical_functions.sum`, :func:`~gridkit._statistical_functions.mean`

CICD
 - Allow for manual triggering of documentation pipeline

Version 0.4.6 (September 4, 2023)
---------------------------------
Features
 - Make 'index' argument optional in ``BoundedGrid.value``

Documentation
 - Add example :ref:`partial_overlap.py <example partial overlap>`
 - Update the way docs are build in the :ref:`contributing guide <contributing>`
 - Improve docstring of ``BoundedGrid.value``

Version 0.4.5 (August 27, 2023)
-------------------------------
Fixes
 - Replace all mentions of ``read_geotiff`` in example gallery to ``write_geotiff``
 - build docs without referencing setup.py

Misc
 - Add test to verify if the documentation builds succesfully
 - Add docs_require to tests_require in setup.py
 - remove restriction on sphinx version

Version 0.4.4 (August 27, 2023)
-------------------------------
Fixes
 - Add missing matplotlib to docs_require

Version 0.4.3 (August 27, 2023)
-------------------------------
Fixes
 - Pin sphinx version to prevent docs build step from erroring

Version 0.4.2 (August 27, 2023)
-------------------------------
Fixes
 - Fix ``to_crs`` on :class:`.HexGrid` and :class:`.RectGrid` (only worked on bounded equivalents)

Documentation
 - Improved docstrings for ``to_crs`` on :class:`.BaseGrid`,  :class:`.HexGrid`,  :class:`.RectGrid`,  ``BoundedHexGrid`` and  ``BoundedRectGrid``
 - Add docstrings to :func:`.read_raster` and :func:`.write_raster`

Misc
 - Import :class:`.GridIndex`, :func:`.validate_index`, :class:`.BaseGrid`, :class:`.RectGrid`, :class:`.HexGrid`, ``BoundedRectGrid`` and ``BoundedHexGrid`` as part of gridkit to make for more convenient importing (eg `from gridkit import HexGrid`)
 - Move pytest and matplotlib requirements from requirements.txt to tests_require in setup.py
 - Rename ``read_geotiff`` to :func:`.read_raster`. The former will be deprecated in a future release.

Version 0.4.1 (August 20, 2023)
-------------------------------
Features
 - make :class:`~gridkit.index.GridIndex` hashable so it works as pandas index
 - remove any empty axis on :class:`~gridkit.index.GridIndex` initialization

Documentation
 - create example script :ref:`aggregate.py <example aggregate>`
 - rename ``Shape interactions`` section to ``Vector data interactions``
 - create ``doc_utils.py`` to contain helper functions for plotting and input generation used in examples

Version 0.4.0 (August 13, 2023)
-------------------------------
Features
 - :class:`~gridkit.index.GridIndex` class to unify index representation
 - :func:`~gridkit.index.validate_index` decorator to turn any index represetntation into a GridIndex on function call
 - Operations that return grid indices now return GridIndex instances instead of numpy arrays

Version 0.3.1 (July 23, 2023)
-----------------------------
Features
 - add ``BoundedHexGrid.numpy_id_to_grid_id()`` to ``BoundedHexGrid``
 - add ``BoundedHexGrid.grid_id_to_numpy_id()`` to ``BoundedHexGrid``

Fixes
 - resolve shift in data when using comparisson and mathematical operators on BoudedHexGrid

Documentation
 - Add examle on coordinate transformations

Version 0.3.0 (July 16, 2023)
-----------------------------

Features
 - Resample method for BoundedHexGrid
 - Bilinear interpolation method for BoundedHexGrid
 - Split ``Interpolate`` method from ``resample`` method
 - Codecov integration

CICD
 - black and isort checks in test pipeline

Documentation
 - Add missing docstrings to resample method

Misc
 - reformat python files using black and isort
 - move ``Resample`` method one step up in the inheritance hierarchy, to BoundedGrid

Version 0.2.0 (July 10, 2023)
-----------------------------

Features
 - Add hex_grid.HexGrid class
 - Add hex_grid.BoundedHexGrid class
 - `to_shapely()` on bounded grids returns the shapes in the bounds when no index is supplied
 - add action for pytest and doctest on push
 - turn bounded_grid.indices into a property

Fixes
 - set proper version when documentation is build

Documentation
 - build documentation when tagged instead of merged in main
 - add example "Hexagon grids"
 - add example "Cell selection using other grids"
 - add example "Resampling"
 - use hexagons instead of squares in example "Interpolate from points"


Version 0.1.1 (March 17, 2023)
------------------------------

Fixes
 - Fix `__version__`` missing an ending quotation mark


Version 0.1.0 (March 17, 2023)
------------------------------
 - release first version to PyPi
