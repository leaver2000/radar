"""
Utilitys and functions needed to access data and interpolate 3 different sources of data

the intent of this module is to provide a high level interface to gather data onto a common grid
for the construction of a dataset to be used to train a machine learning model.






"""

from __future__ import annotations


from typing import Any
import dataclasses
import datetime
import numpy as np


@dataclasses.dataclass
class DataRequest:
    time: datetime.datetime


@dataclasses.dataclass
class Payload[T]:
    data: T
    request: DataRequest


# get data
def get_level3_data(r: DataRequest) -> Payload[np.ndarray[Any, np.dtype[np.float32]]]: ...
def get_metsat_data(r: DataRequest) -> Payload[np.ndarray[Any, np.dtype[np.float32]]]: ...
def get_hrrr_data(r: DataRequest) -> Payload[np.ndarray[Any, np.dtype[np.float32]]]: ...
