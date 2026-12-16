#  Copyright 2023 Google LLC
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

"""SELECT for the molecular tensor hypercontraction (THC) hamiltonian"""

from functools import cached_property
from typing import Dict, Optional, Tuple, TYPE_CHECKING

import numpy as np
from attrs import evolve, field, frozen

from qualtran import (
    AddControlledT,
    Bloq,
    bloq_example,
    BloqBuilder,
    BloqDocSpec,
    BQUInt,
    CtrlSpec,
    QAny,
    QBit,
    QFxp,
    Register,
    Signature,
    SoquetT,
)
from qualtran.bloqs.basic_gates import CSwap, XGate
from qualtran.bloqs.chemistry.black_boxes import ApplyControlledZs
from qualtran.bloqs.chemistry.quad_fermion.givens_bloq import RealGivensRotationByPhaseGradient
from qualtran.bloqs.data_loading.qroam_clean import QROAMClean, QROAMCleanAdjointWrapper
from qualtran.bloqs.multiplexers.select_base import SelectOracle
from qualtran.bloqs.rotations.phase_gradient import PhaseGradientState

if TYPE_CHECKING:
    from qualtran.resource_counting import BloqCountDictT, SympySymbolAllocator


def _leaf_tensor_to_givens_rotations(eta: np.ndarray, num_bits_theta: int) -> np.ndarray:
    r"""Compute Givens rotation angles for transformation from orbital basis to THC

    Given the THC leaf tensor $\eta$ of shape $(M, N/2)$, this function computes the
    $N/2 - 1$ Givens rotation angles, $\theta$, that rotate from the standard basis to
    the THC basis for each $\mu \in [0, M-1]$.

    Args:
        eta: THC leaf tensor of shape (M, N/2).
        num_bits_theta: Precision $\beth$ (in bits) for the rotation angles.

    Returns:
        thetas: Integer array of shape (N/2 - 1,) containing angles $\theta$.

    References:
        [Quantum computing enhanced computational catalysis](https://arxiv.org/abs/2007.14460).
            Burg, Low, et al. 2021. Eq. 57
    """
    assert len(eta.shape) == 2
    num_mu, num_spatial = eta.shape
    num_angles = num_spatial - 1
    if num_angles <= 0:
        return np.zeros((0, num_mu), dtype=int)
    thetas = np.zeros((num_angles, num_mu), dtype=int)
    dtype = QFxp(num_bits_theta, num_bits_theta, signed=False)
    fpi = 4 * np.pi
    for mu in range(num_mu):
        eta_mu = eta[mu]
        norm = np.linalg.norm(eta_mu)
        if norm < 1e-12:
            continue
        u = eta_mu / norm

        # solve for first theta
        theta_first = (np.arctan2(u[num_angles], u[num_angles - 1]) + 2 * np.pi) % (2 * np.pi)
        thetas[num_angles - 1, mu] = dtype.to_fixed_width_int(theta_first / fpi)
        hypot = u[-1] ** 2 + u[-2] ** 2

        # solve for remaining thetas
        for i in range(num_angles - 2, -1, -1):
            theta_next = np.arctan2(np.sqrt(hypot), u[i])
            thetas[i, mu] = dtype.to_fixed_width_int(theta_next / fpi)
            hypot += u[i] ** 2
    return thetas


@frozen
class THCRotations(Bloq):
    r"""Bloq for rotating into THC basis through Givens rotation network.

    This is accounting for In-data:rot and In-R in Fig. 7 of the THC paper (Ref.
    1).

    The bloq loads $N/2 - 1$ Givens rotation angles from the selection register
    using a plain QROM, prepares a phase gradient state, applies $N/2 - 1$ real
    Givens rotations between spatial orbitals using `RealGivensRotationByPhaseGradient`,
    and uncomputes the phase gradient state, leaving the rotation angles in `data`.

    Args:
        num_mu: THC auxiliary index dimension $M$
        num_spin_orb: number of spin orbitals $N$ (number of spatial orbitals = $N/2$).
        num_bits_theta: Number of bits of precision for the rotations. Called
            $\beth$ in the reference.
        erase_block_size: Block size for QROAM erasure in the adjoint (rounded up to a power
            of two), or None to use `QROAMClean.adjoint()`'s default.
        two_body_only: Whether to only apply the two body Hamiltonian. This reduces the QROM size.
        angles_data: Optional tuple of tuples of integer-quantized angles.
            If None, default (zero) angle data is used.
        is_adjoint: Whether to dagger this bloq.

    Registers:
        data: Register storing the loaded rotation angle data (erased when `is_adjoint=True`).
        sel: Selection register indexing $\mu$ (or one-body orbital).
        trg: Target spatial orbitals register of size $N/2$.

    References:
        [Even more efficient quantum computations of chemistry through
            tensor hypercontraction](https://arxiv.org/pdf/2011.03494.pdf) Fig. 7.
        [Quantum computing enhanced computational catalysis](https://arxiv.org/abs/2007.14460).
            Burg, Low, et al. 2021. Eq. 73
    """

    num_mu: int
    num_spin_orb: int
    num_bits_theta: int
    erase_block_size: Optional[int] = None
    two_body_only: bool = False
    angles_data: Optional[Tuple[Tuple[int, ...], ...]] = field(
        default=None,
        repr=False,
        converter=lambda d: None if d is None else tuple(tuple(int(x) for x in row) for row in d),
    )
    is_adjoint: bool = False

    @classmethod
    def from_hamiltonian_coeffs(
        cls,
        eta: np.ndarray,
        num_bits_theta: int,
        tpq: Optional[np.ndarray] = None,
        erase_block_size: Optional[int] = None,
        two_body_only: bool = False,
    ) -> 'THCRotations':
        r"""Construct THCRotations from Hamiltonian coefficients.

        Args:
            eta: THC leaf tensor of shape (M, N/2).
            num_bits_theta: Number of bits of precision for the rotation angles ($\beth$).
            tpq: Optional modified one-body Hamiltonian of shape (N/2, N/2) or (N/2,).
            erase_block_size: Block size for QROAM erasure in the adjoint, or None for default.
            two_body_only: Whether to only apply the two body Hamiltonian.

        Returns:
            Constructed THCRotations object.
        """
        num_mu, num_spatial = eta.shape
        num_spin_orb = 2 * num_spatial
        thetas_2body = _leaf_tensor_to_givens_rotations(eta, num_bits_theta=num_bits_theta)
        if two_body_only:
            angles_data = thetas_2body
        else:
            if tpq is not None:
                _, u = np.linalg.eigh(tpq)
                thetas_1body = _leaf_tensor_to_givens_rotations(u.T, num_bits_theta=num_bits_theta)
            else:
                # pad with zeros
                num_angles = num_spatial - 1
                thetas_1body = np.zeros((num_angles, num_spatial), dtype=int)
            angles_data = np.concatenate([thetas_2body, thetas_1body], axis=1)

        return cls(
            num_mu=num_mu,
            num_spin_orb=num_spin_orb,
            num_bits_theta=num_bits_theta,
            erase_block_size=erase_block_size,
            two_body_only=two_body_only,
            angles_data=tuple(tuple(int(x) for x in row) for row in angles_data),
        )

    @property
    def num_spatial(self) -> int:
        return self.num_spin_orb // 2

    @property
    def num_angles(self) -> int:
        return self.num_spatial - 1

    @property
    def data_bitsize(self) -> int:
        return self.num_angles * self.num_bits_theta

    @property
    def num_terms(self) -> int:
        if self.two_body_only:
            return self.num_mu
        return self.num_mu + self.num_spatial

    @cached_property
    def selection_bitsize(self) -> int:
        if self.two_body_only:
            return self.num_mu.bit_length()
        return self.num_mu.bit_length() + 1

    @cached_property
    def signature(self) -> Signature:
        return Signature(
            [
                Register("nu_eq_mp1", QBit()),
                Register("data", QAny(bitsize=self.data_bitsize)),
                Register("sel", QAny(bitsize=self.num_mu.bit_length())),
                Register("trg", QAny(bitsize=self.num_spatial)),
            ]
        )

    def adjoint(self) -> 'THCRotations':
        return evolve(self, is_adjoint=not self.is_adjoint)

    def __str__(self) -> str:
        return "In_mu-R†" if self.is_adjoint else "In_mu-R"

    def _build_qroam(self) -> QROAMClean:
        target_bitsizes = (self.num_bits_theta,) * self.num_angles
        if self.angles_data is None:
            return QROAMClean.build_from_bitsize(
                (self.num_terms,),
                target_bitsizes=target_bitsizes,
                selection_bitsizes=(self.selection_bitsize,),
                log_block_sizes=(0,),
            )

        # pad angles array if necessary for one electron terms
        angles_data = tuple(
            col + (0,) * max(0, self.num_terms - len(col)) for col in self.angles_data
        )
        if not self.two_body_only:
            # One-body rows start at 2**num_mu.bit_length() because nu_eq_mp1 is the MSB.
            unused = (0,) * (2 ** self.num_mu.bit_length() - self.num_mu)
            angles_data = tuple(
                col[: self.num_mu] + unused + col[self.num_mu :] for col in angles_data
            )
        return QROAMClean(
            data_or_shape=angles_data,
            target_bitsizes=target_bitsizes,
            selection_bitsizes=(self.selection_bitsize,),
            log_block_sizes=(0,),
        )

    def _build_qroam_adjoint(self) -> QROAMCleanAdjointWrapper:
        qroam_adjoint = self._build_qroam().adjoint()
        if self.erase_block_size is None:
            return qroam_adjoint
        log_block_size = (int(self.erase_block_size) - 1).bit_length()
        return qroam_adjoint.with_log_block_sizes((log_block_size,))

    def build_call_graph(self, ssa: 'SympySymbolAllocator') -> 'BloqCountDictT':
        if self.num_angles <= 0:
            return {}
        pg = PhaseGradientState(self.num_bits_theta)
        givens = RealGivensRotationByPhaseGradient(self.num_bits_theta)
        if self.is_adjoint:
            qroam_adjoint = self._build_qroam_adjoint()
            return {qroam_adjoint: 1, pg: 1, givens.adjoint(): self.num_angles, pg.adjoint(): 1}
        qroam = self._build_qroam()
        return {qroam: 1, pg: 1, givens: self.num_angles, pg.adjoint(): 1}

    def build_composite_bloq(
        self,
        bb: 'BloqBuilder',
        nu_eq_mp1: 'SoquetT',
        data: 'SoquetT',
        sel: 'SoquetT',
        trg: 'SoquetT',
    ) -> Dict[str, 'SoquetT']:
        if self.num_angles <= 0:
            return {'nu_eq_mp1': nu_eq_mp1, 'data': data, 'sel': sel, 'trg': trg}

        if self.is_adjoint:
            # The QROAM adjoint hardcodes the optimal block sizes, this generates
            # the default adjoint and then overwrites the QROAM block size
            cbloq = evolve(self, is_adjoint=False).decompose_bloq().adjoint()
            soq_map = bb.initial_soq_map(cbloq.signature.lefts())
            for binst, in_soqs, old_out_soqs in cbloq.iter_bloqsoqs():
                bloq = binst.bloq
                if isinstance(bloq, QROAMCleanAdjointWrapper):
                    bloq = self._build_qroam_adjoint()
                new_out_soqs = bb.add_t(bloq, **bb.map_soqs(in_soqs, soq_map))
                soq_map.extend(zip(old_out_soqs, new_out_soqs))
            return bb.map_soqs(cbloq.final_soqs(), soq_map)

        bb.free(data)
        qroam = self._build_qroam()
        if not self.two_body_only:
            qroam_sel: 'SoquetT' = bb.join(np.array([nu_eq_mp1, *bb.split(sel)]))
        else:
            qroam_sel = sel

        sel_res = bb.add_d(qroam, selection=qroam_sel)
        if not self.two_body_only:
            soqs_split = bb.split(sel_res['selection'])
            nu_eq_mp1 = soqs_split[0]
            sel = bb.join(soqs_split[1:])
        else:
            sel = sel_res['selection']

        targets = [sel_res[f'target{i}_'] for i in range(self.num_angles)]

        pg = bb.add(PhaseGradientState(self.num_bits_theta))
        q_trg = bb.split(trg)
        for k in range(self.num_angles):
            q_trg[k], q_trg[k + 1], targets[k], pg = bb.add(
                RealGivensRotationByPhaseGradient(self.num_bits_theta),
                target_i=q_trg[k],
                target_j=q_trg[k + 1],
                rom_data=targets[k],
                phase_gradient=pg,
            )

        bb.add(PhaseGradientState(self.num_bits_theta).adjoint(), phase_grad=pg)
        data = bb.join(np.concatenate([bb.split(tgt) for tgt in targets]))
        return {'nu_eq_mp1': nu_eq_mp1, 'data': data, 'sel': sel, 'trg': bb.join(q_trg)}


@frozen
class SelectTHC(SelectOracle):
    r"""SELECT for THC Hamiltonian.

    Args:
        num_mu: THC auxiliary index dimension $M$
        num_spin_orb: number of spin orbitals $N$
        num_bits_theta: Number of bits of precision for the rotations. Called
            $\beth$ in the reference.
        keep_bitsize: number of bits for keep register for coherent alias
            sampling. This can be determined from the PrepareTHC bloq. See
            https://github.com/quantumlib/Qualtran/issues/549
        kr1: block sizes for QROM erasure for outputting rotation angles. See Eq 34.
        kr2: block sizes for QROM erasure for outputting rotation angles. This
            is for the second QROM (eq 35)
        control_val: A control bit for the entire gate.
        eta: Optional THC leaf tensor of shape (M, N/2).

    Registers:
        succ: success flag qubit from uniform state preparation
        nu_eq_mp1: flag for if $\nu = M+1$
        mu: $\mu$ register.
        nu: $\nu$ register.
        plus_mn: Flag controlling swaps between mu and nu. Note that as per the
            Reference, the swaps are NOT performed as part of SELECT as they're
            accounted for during Prepare.
        plus_a / plus_b: plus state for controlled swaps on spins.
        sigma: ancilla register for alias sampling.
        rot: ancilla register for uniform superposition rotation.
        sys_a / sys_b : System registers for (a)lpha/(b)eta orbitals.

    References:
        [Even more efficient quantum computations of chemistry through
            tensor hypercontraction](https://arxiv.org/pdf/2011.03494.pdf) Fig. 7.
    """

    num_mu: int
    num_spin_orb: int
    num_bits_theta: int
    keep_bitsize: int
    kr1: Optional[int] = None
    kr2: Optional[int] = None
    control_val: Optional[int] = None
    eta: Optional[np.ndarray] = field(
        default=None,
        eq=lambda x: None if x is None else (x.shape, x.dtype, x.tobytes()),
        repr=False,
    )
    tpq: Optional[np.ndarray] = field(
        default=None,
        eq=lambda x: None if x is None else (x.shape, x.dtype, x.tobytes()),
        repr=False,
    )

    @cached_property
    def control_registers(self) -> Tuple[Register, ...]:
        return () if self.control_val is None else (Register('control', QBit()),)

    @cached_property
    def selection_registers(self) -> Tuple[Register, ...]:
        return (
            Register("succ", BQUInt(bitsize=1)),
            Register("nu_eq_mp1", BQUInt(bitsize=1)),
            Register(
                "mu", BQUInt(bitsize=(self.num_mu).bit_length(), iteration_length=self.num_mu + 1)
            ),
            Register(
                "nu", BQUInt(bitsize=(self.num_mu).bit_length(), iteration_length=self.num_mu + 1)
            ),
            Register("plus_mn", BQUInt(bitsize=1)),
            Register("plus_a", BQUInt(bitsize=1)),
            Register("plus_b", BQUInt(bitsize=1)),
            Register("sigma", BQUInt(bitsize=self.keep_bitsize)),
            Register("rot", BQUInt(bitsize=1)),
        )

    @cached_property
    def target_registers(self) -> Tuple[Register, ...]:
        return (
            Register("sys_a", QAny(bitsize=self.num_spin_orb // 2)),
            Register("sys_b", QAny(bitsize=self.num_spin_orb // 2)),
        )

    def build_composite_bloq(self, bb: 'BloqBuilder', **soqs: 'SoquetT') -> Dict[str, 'SoquetT']:
        succ = soqs['succ']
        nu_eq_mp1 = soqs['nu_eq_mp1']
        mu = soqs['mu']
        nu = soqs['nu']
        plus_mn = soqs['plus_mn']
        plus_a = soqs['plus_a']
        plus_b = soqs['plus_b']
        sigma = soqs['sigma']
        rot = soqs['rot']
        sys_a = soqs['sys_a']
        sys_b = soqs['sys_b']
        plus_b, sys_a, sys_b = bb.add(CSwap(self.num_spin_orb // 2), ctrl=plus_b, x=sys_a, y=sys_b)
        # Rotations
        n_spatial = self.num_spin_orb // 2
        n_angles = n_spatial - 1
        data_bitsize = n_angles * self.num_bits_theta
        data = bb.allocate(data_bitsize)
        if self.eta is not None:
            thc_rot = THCRotations.from_hamiltonian_coeffs(
                self.eta,
                self.num_bits_theta,
                tpq=self.tpq,
                erase_block_size=self.kr1,
                two_body_only=False,
            )
        else:
            thc_rot = THCRotations(
                num_mu=self.num_mu,
                num_spin_orb=self.num_spin_orb,
                num_bits_theta=self.num_bits_theta,
                erase_block_size=self.kr1,
                two_body_only=False,
            )
        nu_eq_mp1, data, mu, sys_a = bb.add(
            thc_rot, nu_eq_mp1=nu_eq_mp1, data=data, sel=mu, trg=sys_a
        )
        # Controlled Z_0
        (succ,), sys_b = bb.add(
            ApplyControlledZs(cvs=(1,), bitsize=self.num_spin_orb // 2),
            ctrls=np.asarray([succ]),
            system=sys_b,
        )
        # Undo rotations
        nu_eq_mp1, data, mu, sys_a = bb.add(
            thc_rot.adjoint(), nu_eq_mp1=nu_eq_mp1, data=data, sel=mu, trg=sys_a
        )
        plus_b, sys_a, sys_b = bb.add(CSwap(self.num_spin_orb // 2), ctrl=plus_b, x=sys_a, y=sys_b)

        plus_mn = bb.add(XGate(), q=plus_mn)

        # Swap spins
        # Should be a negative control..
        nu_eq_mp1, plus_a, plus_b = bb.add(CSwap(1), ctrl=nu_eq_mp1, x=plus_a, y=plus_b)
        # swap mu / nu
        nu_eq_mp1, mu, nu = bb.add(CSwap(self.num_mu.bit_length()), ctrl=nu_eq_mp1, x=mu, y=nu)

        # System register spin swaps
        plus_b, sys_a, sys_b = bb.add(CSwap(self.num_spin_orb // 2), ctrl=plus_b, x=sys_a, y=sys_b)

        # Rotations
        if self.eta is not None:
            thc_rot_two_body = THCRotations.from_hamiltonian_coeffs(
                self.eta,
                self.num_bits_theta,
                tpq=self.tpq,
                erase_block_size=self.kr2,
                two_body_only=True,
            )
        else:
            thc_rot_two_body = THCRotations(
                num_mu=self.num_mu,
                num_spin_orb=self.num_spin_orb,
                num_bits_theta=self.num_bits_theta,
                erase_block_size=self.kr2,
                two_body_only=True,
            )
        nu_eq_mp1, data, mu, sys_a = bb.add(
            thc_rot_two_body, nu_eq_mp1=nu_eq_mp1, data=data, sel=mu, trg=sys_a
        )
        # Controlled Z_0
        (succ, nu_eq_mp1), sys_b = bb.add(
            ApplyControlledZs(cvs=(1, 0), bitsize=self.num_spin_orb // 2),
            ctrls=(succ, nu_eq_mp1),
            system=sys_b,
        )
        # Undo rotations
        nu_eq_mp1, data, mu, sys_a = bb.add(
            thc_rot_two_body.adjoint(), nu_eq_mp1=nu_eq_mp1, data=data, sel=mu, trg=sys_a
        )

        # Clean up
        plus_b, sys_a, sys_b = bb.add(CSwap(self.num_spin_orb // 2), ctrl=plus_b, x=sys_a, y=sys_b)

        # Undo the mu-nu swaps
        bb.free(data)
        out_soqs = {
            'succ': succ,
            'nu_eq_mp1': nu_eq_mp1,
            'mu': mu,
            'nu': nu,
            'plus_mn': plus_mn,
            'plus_a': plus_a,
            'plus_b': plus_b,
            'sigma': sigma,
            'rot': rot,
            'sys_a': sys_a,
            'sys_b': sys_b,
        }
        if self.control_val is not None:
            out_soqs['control'] = soqs['control']

        return out_soqs

    def get_ctrl_system(self, ctrl_spec: 'CtrlSpec') -> Tuple['Bloq', 'AddControlledT']:
        from qualtran.bloqs.mcmt.specialized_ctrl import get_ctrl_system_1bit_cv

        return get_ctrl_system_1bit_cv(
            self,
            ctrl_spec=ctrl_spec,
            current_ctrl_bit=self.control_val,
            get_ctrl_bloq_and_ctrl_reg_name=lambda cv: (evolve(self, control_val=cv), 'control'),
        )


@bloq_example
def _thc_rotations() -> THCRotations:
    rng = np.random.default_rng(42)
    eta = rng.normal(size=(2, 4))
    tpq = rng.normal(size=(4, 4))
    tpq = 0.5 * (tpq + tpq.T)
    thc_rotations = THCRotations.from_hamiltonian_coeffs(eta, num_bits_theta=12, tpq=tpq)
    return thc_rotations


_THC_ROTATIONS = BloqDocSpec(bloq_cls=THCRotations, examples=(_thc_rotations,))


@bloq_example
def _thc_sel() -> SelectTHC:
    num_mu = 10
    num_spin_orb = 2 * 4
    thc_sel = SelectTHC(
        num_mu=num_mu, num_spin_orb=num_spin_orb, num_bits_theta=12, keep_bitsize=10
    )
    return thc_sel


_THC_SELECT = BloqDocSpec(bloq_cls=SelectTHC, examples=(_thc_sel,))
