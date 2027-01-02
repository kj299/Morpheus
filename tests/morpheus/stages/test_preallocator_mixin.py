#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
How a source's missing columns are added to the frame it emits, in CPU mode.

The mixin adds them to a small pandas frame in one step and to a large one in turn, because each is the faster there.
These hold both to what preallocation means, each missing column set on the frame in turn, and hold the message to
being the one that gets them. `tests/morpheus/pipeline/test_preallocation_pipe.py` runs the mixin inside pipelines; its
folder needs a GPU even to load, so a run on CPU alone reads none of it.
"""

import threading
from collections import OrderedDict

import numpy as np
import pandas as pd
import pytest

from morpheus.common import TypeId
from morpheus.common import typeid_to_numpy_str
from morpheus.messages import ControlMessage
from morpheus.messages import MessageMeta
from morpheus.pipeline.preallocator_mixin import TOGETHER_MAX_ROWS
from morpheus.pipeline.preallocator_mixin import TOGETHER_MIN_COLUMNS
from morpheus.pipeline.preallocator_mixin import PreallocatorMixin


class _Preallocator(PreallocatorMixin):
    """The mixin by itself, as a source that needs the columns given."""

    def __init__(self, needed_columns: dict):
        self.set_needed_columns(OrderedDict(needed_columns))


_TYPES = [TypeId.STRING, TypeId.INT64, TypeId.FLOAT32, TypeId.BOOL8, TypeId.FLOAT64, TypeId.INT32, TypeId.UINT8]


def _needed(count: int) -> dict:
    return {f"needed_{index}": _TYPES[index % len(_TYPES)] for index in range(count)}


def _one_at_a_time(df: pd.DataFrame, needed_columns: dict) -> pd.DataFrame:
    """What preallocation means: each column the frame lacks, set on it in turn."""
    expected = df.copy()

    for (name, type_id) in needed_columns.items():
        if (name not in expected.columns):
            expected[name] = '' if type_id == TypeId.STRING else np.zeros(len(df), typeid_to_numpy_str(type_id))

    return expected


def _frames() -> dict:
    named = pd.DataFrame({"a": [1, 2]}, index=pd.Index([5, 6], name="row"))
    named.columns.name = "column"
    named.attrs["source"] = "a feed"

    return {
        "has some of them":
            pd.DataFrame({
                "a": [1, 2, 3], "needed_1": [7, 8, 9], "needed_4": ["x", "y", None]
            }),
        "one row":
            pd.DataFrame({"a": [None]}),
        "a repeated index":
            pd.DataFrame({"a": range(4)}, index=[1, 1, 0, 0]),
        "a slice":
            pd.DataFrame({
                "a": range(9), "b": list("abcdefghi")
            }).iloc[3:6],
        "no rows":
            pd.DataFrame({"a": []}),
        "no columns":
            pd.DataFrame(index=range(3)),
        "extension types":
            pd.DataFrame({
                "a": pd.array([1, None], "Int64"), "b": pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True)
            }),
        "names and attributes":
            named,
        "times for an index":
            pd.DataFrame({"a": [1, 2]}, index=pd.date_range("2026-01-01", periods=2, freq="D")),
        "column names with levels":
            pd.DataFrame([[1, 2]], columns=pd.MultiIndex.from_tuples([("a", "x"), ("a", "y")])),
        "the most rows added together":
            pd.DataFrame({"a": range(TOGETHER_MAX_ROWS)}),
        "one row more":
            pd.DataFrame({"a": range(TOGETHER_MAX_ROWS + 1)})
    }


@pytest.mark.parametrize("count", [0, 1, TOGETHER_MIN_COLUMNS - 1, TOGETHER_MIN_COLUMNS + 2, 45])
@pytest.mark.parametrize("name", list(_frames()))
def test_preallocating_together_is_preallocating_one_at_a_time(name: str, count: int):
    df = _frames()[name]
    before = df.copy()
    expected = _one_at_a_time(df, _needed(count))

    widened = _Preallocator(_needed(count))._preallocate_df(df)

    pd.testing.assert_frame_equal(widened, expected)
    assert list(widened.dtypes) == list(expected.dtypes)
    assert widened.columns.name == expected.columns.name and widened.attrs == expected.attrs
    # The frame it was given keeps the columns it had, whichever way the others were added.
    pd.testing.assert_frame_equal(df, before)
    assert (widened is df) == (len(expected.columns) == len(df.columns))


@pytest.mark.cpu_mode
@pytest.mark.parametrize("count", [1, 45])
def test_a_frame_emitted_again_gives_the_same_columns(count: int):
    # Making a message's index sliceable names that index in place. Shared with the source's frame, the name
    # reached it, and the next message made from it had a column of another name.
    df = pd.DataFrame({"a": [1, 2, 3]}, index=[1, 1, 0])

    for _ in range(2):
        meta = _Preallocator(_needed(count))._preallocate_meta(MessageMeta(df))
        assert meta.ensure_sliceable_index() == "_index_"
        assert meta.get_column_names() == ["_index_", "a", *_needed(count)]
        assert df.index.name is None


@pytest.mark.parametrize("rows, count, together",
                         [
                             (1, TOGETHER_MIN_COLUMNS, True),
                             (TOGETHER_MAX_ROWS, TOGETHER_MIN_COLUMNS, True),
                             (TOGETHER_MAX_ROWS + 1, 45, False),
                             (1, TOGETHER_MIN_COLUMNS - 1, False),
                         ])
def test_columns_are_added_together_only_where_that_is_the_faster(monkeypatch, rows: int, count: int, together: bool):
    joined = []
    concat = pd.concat
    monkeypatch.setattr(pd, "concat", lambda *args, **kwargs: joined.append(1) or concat(*args, **kwargs))

    _Preallocator(_needed(count))._preallocate_df(pd.DataFrame({"a": range(rows)}))

    assert (len(joined) == 1) == together


@pytest.mark.cpu_mode
@pytest.mark.parametrize("count", [1, 45])
@pytest.mark.parametrize("wrapped", [False, True])
def test_the_message_itself_gets_the_columns(count: int, wrapped: bool):
    # A control message and its payload, and anything else that holds the message, read one frame: the message's.
    meta = MessageMeta(pd.DataFrame({"a": [1, 2]}))
    preallocator = _Preallocator(_needed(count))

    if (wrapped):
        message = ControlMessage()
        message.payload(meta)
        assert preallocator._preallocate_control(message) is message
        assert message.payload() is meta
    else:
        assert preallocator._preallocate_meta(meta) is meta

    assert meta.get_column_names() == ["a", *_needed(count)]

    with meta.mutable_dataframe() as df:
        df["needed_0"] = ["x", "y"]

    assert meta.copy_dataframe()["needed_0"].tolist() == ["x", "y"]


@pytest.mark.cpu_mode
def test_the_message_is_locked_while_its_frame_is_replaced(monkeypatch):
    meta = MessageMeta(pd.DataFrame({"a": [1]}))
    preallocator = _Preallocator(_needed(45))
    taken = []

    def _from_another_thread(df):
        thread = threading.Thread(target=lambda: taken.append(meta._mutex.acquire(blocking=False)))
        thread.start()
        thread.join()

        return df.assign(needed_0="")

    monkeypatch.setattr(preallocator, "_preallocate_df", _from_another_thread)
    preallocator._preallocate_meta(meta)

    assert taken == [False]
    assert meta.get_column_names() == ["a", "needed_0"]
