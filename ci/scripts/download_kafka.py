#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Download Kafka for testing."""

import hashlib
import os
import pathlib
import tempfile
import urllib.request

import pytest_kafka
from pytest_kafka.install import set_up_kafka

# The newest 3.x release: the test fixture starts ZooKeeper, which 4.0 no longer has. Only Apache's archive server has
# it. The download server drops older releases, and on 2027-01-02 it held none before 4.1.2.
DEFAULT_KAFKA_URL = 'https://archive.apache.org/dist/kafka/3.9.2/kafka_2.13-3.9.2.tgz'
DEFAULT_KAFKA_TAR_ROOTDIR = 'kafka_2.13-3.9.2/'
# What Apache publishes beside it, in kafka_2.13-3.9.2.tgz.sha512
DEFAULT_KAFKA_SHA512 = ('01186a5086b5ae753811ee71808a797baec1303d4e0d4b1c0acf42c489654a7b'
                        '8988136f8469d0b66f0be439f8e3e9b816171ea0b0d7a36462b07aa2d3ef0023')


def main():
    """Main function."""
    kafka_url = os.environ.get('MORPHEUS_KAFKA_URL', DEFAULT_KAFKA_URL)
    kafka_tar_dir = os.environ.get('MORPHEUS_KAFKA_TAR_DIR', DEFAULT_KAFKA_TAR_ROOTDIR)
    expected = DEFAULT_KAFKA_SHA512 if kafka_url == DEFAULT_KAFKA_URL else os.environ.get('MORPHEUS_KAFKA_SHA512')
    pytest_kafka_dir = os.path.dirname(pytest_kafka.__file__)

    if (not expected):
        raise SystemExit("MORPHEUS_KAFKA_URL names another archive: set MORPHEUS_KAFKA_SHA512 to its SHA-512")

    with tempfile.TemporaryDirectory() as scratch:
        archive = pathlib.Path(scratch, 'kafka.tgz')
        urllib.request.urlretrieve(kafka_url, archive)

        # The tests start the programs in it, and set_up_kafka compares nothing, so this comes before it unpacks
        with open(archive, 'rb') as handle:
            found = hashlib.file_digest(handle, 'sha512').hexdigest()

        if (found != expected.lower()):
            raise SystemExit(f"{kafka_url} has the SHA-512 {found} and not {expected}: nothing was unpacked")

        set_up_kafka(kafka_url=archive.as_uri(), kafka_tar_rootdir=kafka_tar_dir, extract_location=pytest_kafka_dir)


if __name__ == '__main__':
    main()
