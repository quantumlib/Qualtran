#  Copyright 2024 Google LLC
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import pytest

import qualtran.testing as qlt_testing
from qualtran.bloqs.cryptography._factoring_shims import MeasureQFT
from qualtran.bloqs.cryptography.rsa.rsa_phase_estimate import _rsa_pe, _rsa_pe_small
from qualtran.resource_counting import get_cost_value, QubitCount


@pytest.mark.parametrize('bloq', [_rsa_pe_small, _rsa_pe])
def test_rsa_pe(bloq_autotester, bloq):
    bloq_autotester(bloq)


def test_measure_qft_decomposition():
    qlt_testing.assert_valid_bloq_decomposition(MeasureQFT(n=2))


def test_rsa_pe_small_qubit_count():
    assert get_cost_value(_rsa_pe_small.make(), QubitCount()) > 0


@pytest.mark.notebook
def test_notebook():
    qlt_testing.execute_notebook('rsa')
