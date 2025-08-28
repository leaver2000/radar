from __future__ import annotations
from typing_extensions import override
import numpy as np
from typing import Any, Literal, Unpack, TypedDict

import pykdtree.kdtree as pykdtree
from numpy.typing import NDArray
from typing import Annotated


EARTH_RADIUS_M = 6378137
EARTH_RADIUS_KM = EARTH_RADIUS_M / 1000.0
EARTH_RADIUS_FT = EARTH_RADIUS_M * 3.28084
METERS_PER_DEGREE = 2 * np.pi * EARTH_RADIUS_M / 360
KM_PER_DEGREE = 2 * np.pi * EARTH_RADIUS_KM / 360


def cartesian(
    x: np.ndarray,
    y: np.ndarray,
    /,
    *,
    r: float = EARTH_RADIUS_M,
    radians: bool = True,
    dtype: Literal["float32", "float64"]
    | type[np.floating[Any]]
    | np.dtype[np.floating[Any]]
    | None = None,
) -> NDArray[np.floating[Any]]:
    """Convert longitude and latitude coordinates to Cartesian coordinates.

    Args:
        x: Longitude values.
        y: Latitude values.
        r: Radius of the Earth in meters. Defaults to EARTH_RADIUS_M.
        radians: Whether the longitude and latitude are in radians. Defaults to True.

    Returns:
        Cartesian coordinates of shape `[..., 3]` in meters.

    Raises:
        ValueError: If x and y have different numbers of dimensions.
    """

    if x.ndim == 1 == y.ndim:
        x, y = np.meshgrid(x, y, indexing="xy")

    xyz = np.empty((*x.shape, 3), dtype=y.dtype, like=x)
    xyz[..., 0] = np.cos(y) * np.cos(x)
    xyz[..., 1] = np.cos(y) * np.sin(x)
    xyz[..., 2] = np.sin(y)

    xyz *= r
    if dtype is not None:
        xyz = xyz.astype(dtype)
    return xyz


def spherical(
    xyz: NDArray[np.floating[Any]], /, *, r: float = EARTH_RADIUS_M
) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
    """Convert Cartesian coordinates to spherical coordinates.

    Args:
        xyz: Cartesian coordinates.
        r: Radius of the Earth in meters. Defaults to EARTH_RADIUS_M.

    Returns:
        Tuple of (longitude, latitude) in degrees.
    """
    xyz = xyz / r
    x = xyz[..., 0]
    y = xyz[..., 1]
    z = xyz[..., 2]
    x = np.arctan2(y, x)
    y = np.arcsin(z)
    return np.degrees(x), np.degrees(y)


class KDTreeQueryKwargs(TypedDict, total=False):
    k: int
    distance_upper_bound: float | None
    sqr_dists: bool
    mask: np.ndarray[Any, np.dtype[Any]] | None


class KDTree(pykdtree.KDTree):
    """The search is only performed on the ``xyz`` coordinates, which will need to be ``computed``
    into memory. The data on the other hand does not need to be explicitly loaded into memory,
    and we can use ``np.take`` to index into the ``dask`` backed ``Zarr`` to only retrieve the
    necessary data from the remote storage.
    """

    @override
    def query(  # type: ignore
        self, tgt: NDArray[np.floating[Any]], **kwargs: Unpack[KDTreeQueryKwargs]
    ) -> tuple[NDArray[np.floating[Any]], NDArray[np.uint]]:
        distances, indices = super().query(tgt, **kwargs)
        if kwargs.get("k", 1) == 1:  # more predictable return type
            distances, indices = distances[..., np.newaxis], indices[..., np.newaxis]
        return distances, indices

    @property
    def dtype(self) -> np.dtype[np.floating[Any]]:
        return self.data.dtype

    @property
    def eps(self) -> np.floating[Any]:
        return np.finfo(self.dtype).eps

    @classmethod
    def from_lon_lat(
        cls,
        lons: Annotated[NDArray[np.floating[Any]], "degrees"],
        lats: Annotated[NDArray[np.floating[Any]], "degrees"],
        dtype: Literal["float32", "float64"]
        | type[np.floating[Any]]
        | np.dtype[np.floating[Any]]
        | None = None,
        leafsize: int = 10,
    ) -> KDTree:
        xyz = cartesian(lons, lats, dtype=dtype)
        return cls(xyz, leafsize=leafsize)

    def resample(
        self,
        x: NDArray[np.floating[Any]],
        lons: Annotated[NDArray[np.floating[Any]] | float, "degrees"],
        lats: Annotated[NDArray[np.floating[Any]] | float, "degrees"],
        method: Literal["idw", "nearest", "mean"] = "idw",
        **kwargs: Unpack[KDTreeQueryKwargs],
    ) -> NDArray[np.floating[Any]]:
        """Resamples the input array `x` based on the given longitude and latitude coordinates.

        Args:
            x (NDArray[np.floating[Any]]): The input array to be resampled.
            lons (Annotated[NDArray[np.floating[Any]] | float, "degrees"]): The longitude coordinates.
            lats (Annotated[NDArray[np.floating[Any]] | float, "degrees"]): The latitude coordinates.
            **kwargs (Unpack[KDTreeQueryKwargs]): Additional keyword arguments for the KDTree query.

        Returns:
            NDArray[T]: The resampled array.

        Raises:
            AssertionError: If the shape of the index array `idx` does not match the expected shape.

        Note:
            K is always 2, as we are only interested in the nearest neighbor and the second nearest
            currently higher values of K are not supported.

            This function uses a KDTree query to resample the input array `x` based on the given
            longitude and latitude coordinates. The resampled array has the same shape as the input
            array, except for the last two dimensions which are replaced with the dimensions of the
            longitude and latitude coordinates.

            If the input array `x` has a shape of (..., Y, X), the resampled array will have a shape
            of (..., len(lats), len(lons)).

            The keyword arguments `kwargs` are passed to the KDTree query function. The default value
            for the `distance_upper_bound` argument is set to 1 degree.
        """
        dtype = self.dtype
        if "distance_upper_bound" not in kwargs:
            kwargs["distance_upper_bound"] = METERS_PER_DEGREE * 4
        if method == "nearest":  # if only wanting the nearest neighbor
            kwargs["k"] = 1
        k = kwargs.get("k", 1)
        if k == 1:
            method = "nearest"

        lons, lats = np.asarray(lons), np.asarray(lats)

        xyz = cartesian(lons, lats, dtype=dtype)

        x = np.reshape(x, x.shape[:-2] + (-1,))  # (...dims, Y, X) -> (...dims, Y*X)
        x = np.transpose(x)  # (Y*X, ...dims)

        (distances, idx) = self.query(xyz, **kwargs)  # (Y*X, K), (Y*X, K)

        idx = np.clip(idx, 0, x.shape[0] - 1)

        x = np.stack([x[idx[:, i]] for i in range(k)], axis=0)  # (K, Y*X, ...dims)
        if method == "idw":  # Inverse Distance Weighting
            w = 1 / (distances.T**2 + 1e-10)
            w = w / np.sum(w, axis=0)
            if x.ndim > 2:  # (K, Y*X, ...dims)
                w = w[..., *([np.newaxis] * (x.ndim - 2))]

            x = np.sum(x * w, axis=0)  # (Y*X, ...dims)
        elif method == "mean":
            x = np.mean(x, axis=0)  # (Y*X, ...dims)
        elif method == "nearest":
            x = x[0, :]

        x = np.reshape(x, (idx.shape[0],) + x.shape[1:])  # (Y*X, ...dims)
        x = np.transpose(x)  # (...dims, Y*X)

        if x.shape[-1] == 1:
            x = x[..., np.newaxis]
            shape = x.shape[:-1] + (1,)
        else:
            shape = x.shape[:-1] + (len(lats), len(lons))

        x = np.reshape(x, shape)

        return x

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} with {self.n} points in {self.ndim} dimensions>"
