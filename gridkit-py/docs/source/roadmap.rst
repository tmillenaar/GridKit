Roadmap
=======

As of release 2.0.0, there are no major features that require a roadmap.
I set out to create an API that would simplify working with triangular, rectangular and hexagonal cell shapes.
Tiles can be used to refer to chunks on these grids and DataTiles can be used to associate raster data with these areas.
The API is centered around queries for many cells at once, and is made performant with a rust backend that can
divide the work over multiple CPU cores. All of these milestones are now largely implemented.

To this end, the primary goals of this project have ben achieved. That is not to say it is done, but only that there
are no major milestones left at the moment.

Currently the API is being kept rather general, and domain specific features can be implemented
while using GridKit, but they will not be made part of the package. Previousely, the roadmap mentioned pathfinding,
as well as FFT and convolutions. These have been scrapped because they are too domain specific. Aggregations
were also on the roadmap, but can be achieved by making use of other packages, like Polars, Pandas or Dask (see
examples :ref:`aggregate_dask.py <example aggregate_dask>` and :ref:`aggregate.py <example aggregate>`).
I therefore do not feel the pressing need to implement my own aggregation flavour at this moment.

Sparse data grids were also mentioned on the roadmap, which to me still seems to have the strongest case to
be implemented someday. For now though, the :class:`.GridIndex` class gets us rather far. By storing grid indices
and arrays, maybe even in a table format like Pandas, would cover a lot of cases that would benefit from sparse grids.
However, if you have a good elevator-pitch for why we would in fact want native support for sparse grids, please
start a GitHub issue.


Not on the Roadmap (original section)
-------------------------------------

Some operations make sense for grids, but are not on the roadmap for GridKit.
Sometimes this is simply because it has not been considered yet,
but sometimes this is because it does not fit with the project's vision, dispite it being a common operation to perform on grids.
Some features that fall in the latter category are mentioned here, in an attempt to explain why this is not being considered at the moment.

If you think one of these features should, in fact, be considered for the roadmap, you can try to make a compelling case in the `issue tracker <https://github.com/tmillenaar/GridKit/issues>`_

Storing data on edges and vertices
""""""""""""""""""""""""""""""""""
There are many types of operations that could benefit from storing the values not in the cell center, but on the vertices or edges instead.
Some solutions utilize some or all of these in combination.
An example would be storing temperature values in a cell and flux at the edges.

While there is clear value in this feature, it is a large effort to develop this and, more importantly, a lot harder to maintain.
Every new feature would have to work on cells, edges and vertices, or specifically exclude a data type and yield the appropriate error.

Instead, it is suggested to create a second grid, offset by half a cellsize, where the centroids of the second grid alight
exactly with the vertices of the original grid. A similar approach can be used to make another grid align with the cell corners.
To make this easy, take a look at the :meth:`.BaseGrid.anchor` method.

Irregualr grids
"""""""""""""""
Not all grids are regular grids. Irregular grids often are grids where the cell shapes vary in shape or size.
This approach, does not match with the architecture of GridKit's implementation.
Implementations involving irregualr grids need to store the information of each cell, such as the location of the vertices.
In GridKit, the location of a cell is inferred, not stored.
This is possible because the cell distribution of a regular grid is predicatable. Irregualr grids would break this
fundamental assumption and therefore are not a good fit for this package.
