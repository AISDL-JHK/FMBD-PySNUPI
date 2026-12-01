"""Generic PDB topology and DCD coordinate trajectory observers."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

import numpy as np


@dataclass(frozen=True)
class InterBodyBond:
    """A topology bond between nodes belonging to two named bodies."""

    body_a: str
    node_a: int
    body_b: str
    node_b: int


def _body_offsets(system: Any) -> dict[str, int]:
    offset, offsets = 0, {}
    for name, body in system.bodies.items():
        offsets[name] = offset
        offset += body.model.n_node
    return offsets


def _combined_bonds(system: Any, inter_body_bonds: Sequence[InterBodyBond]) -> np.ndarray:
    offsets = _body_offsets(system)
    blocks: list[np.ndarray] = []
    for name, body in system.bodies.items():
        if len(body.model.connectivity):
            blocks.append(body.model.connectivity + offsets[name])
    for bond in inter_body_bonds:
        if bond.body_a not in system.bodies or bond.body_b not in system.bodies:
            raise KeyError("inter-body bond names must be registered bodies")
        a, b = system.bodies[bond.body_a], system.bodies[bond.body_b]
        if not 0 <= bond.node_a < a.model.n_node or not 0 <= bond.node_b < b.model.n_node:
            raise IndexError("inter-body bond node index out of range")
        blocks.append(np.array([[offsets[bond.body_a] + bond.node_a, offsets[bond.body_b] + bond.node_b]], dtype=np.int64))
    if not blocks:
        return np.empty((0, 2), dtype=np.int64)
    bonds = np.vstack(blocks)
    bonds = bonds[bonds[:, 0] != bonds[:, 1]]
    return np.unique(np.sort(bonds, axis=1), axis=0)


def _write_conect_records(handle, bonds: np.ndarray) -> None:
    adjacency: dict[int, set[int]] = {}
    for i0, j0 in bonds:
        i, j = int(i0) + 1, int(j0) + 1
        adjacency.setdefault(i, set()).add(j)
        adjacency.setdefault(j, set()).add(i)
    for atom_id, neighbors in sorted(adjacency.items()):
        ordered = sorted(neighbors)
        for start in range(0, len(ordered), 4):
            handle.write(f"CONECT{atom_id:5d}" + "".join(f"{node:5d}" for node in ordered[start:start + 4]) + "\n")


def _format_pdb_coordinate(value: float) -> str:
    """Format one PDB Real(8.n) coordinate without spilling into a neighbor.

    Standard PDB permits only eight characters per coordinate.  Prefer 0.001 Å
    precision, then reduce decimal places only when a large magnitude requires
    it.  For example, ``-1412.858`` becomes ``-1412.86``.
    """
    for precision in range(3, -1, -1):
        formatted = f"{value:8.{precision}f}"
        if len(formatted) == 8:
            return formatted
    raise ValueError(f"PDB coordinate cannot fit into an 8-character field: {value}")


def _snupy_segment_name(helix_id: int) -> str:
    """Match SNUPY's helix SEGID convention for the optional legacy mode."""
    helix_id = int(helix_id)
    return f"H{helix_id}" if helix_id < 1000 else f"C{helix_id - 1000}"


def _snupy_topology(body: Any) -> dict[str, Any] | None:
    """Return validated SNUPY node topology embedded in an FMBD artifact.

    The artifact is deliberately optional so legacy models retain the generic
    FMBD PDB writer behavior.
    """
    topology = body.model.metadata.get("snupy_topology")
    if topology is None:
        return None
    required = ("seq_node", "helix_id", "resid", "etbr_flag", "dox_flag", "chain_id")
    missing = [key for key in required if key not in topology]
    if missing:
        raise KeyError(f"SNUPY topology is missing fields: {missing}")
    n_node = body.model.n_node
    arrays = {key: np.asarray(topology[key]) for key in required[:-1]}
    invalid = [key for key, value in arrays.items() if value.shape != (n_node,)]
    if invalid:
        raise ValueError(f"SNUPY topology fields must have one entry per node: {invalid}")
    chain_id = str(topology["chain_id"])
    if len(chain_id) != 1 or not chain_id.isalnum():
        raise ValueError("SNUPY topology chain_id must be one alphanumeric PDB character")
    return {**arrays, "chain_id": chain_id, "atom_name": str(topology.get("atom_name", "N")), "element": str(topology.get("element", "N"))}


def _pdb_body_ids(names: Sequence[str], supplied: Mapping[str, int] | None) -> dict[str, int]:
    """Resolve unique numeric labels that fit the four-character SEGID field."""
    if supplied is None:
        supplied = {name: index for index, name in enumerate(names)}
    if set(supplied) != set(names):
        raise ValueError("PDB body_ids must contain exactly the registered body names")
    if any(isinstance(value, bool) or not isinstance(value, Integral)
           or not 0 <= value <= 9999 for value in supplied.values()):
        raise ValueError("PDB body_ids must be integers from 0 to 9999")
    result = {name: int(supplied[name]) for name in names}
    if len(set(result.values())) != len(result):
        raise ValueError("PDB body_ids must be unique")
    return result


def _write_helix_mapping(handle, body_id: int, helix_ids: np.ndarray, first_atom: int) -> None:
    """Preserve SNUPY helix IDs as runs of inclusive, one-based atom serials."""
    if not len(helix_ids):
        return
    boundaries = np.r_[0, np.flatnonzero(helix_ids[1:] != helix_ids[:-1]) + 1, len(helix_ids)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        handle.write(
            f"REMARK 951 FMBD HELIX BODY {body_id} ID {int(helix_ids[start])} "
            f"ATOMS {first_atom + start} {first_atom + stop - 1}\n"
        )


@dataclass
class PDBTopologyWriter:
    """Write reconstructed geometry with a unique numeric SEGID per body.

    Body IDs default to zero-based body registration order. Supply a complete
    ``body_ids`` mapping to retain source IDs when exporting a subset. IDs must
    be distinct integers in 0..9999, the four-character PDB SEGID capacity.
    Chain characters are auxiliary and may repeat. SNUPY helix IDs are retained
    in REMARK 951 atom-range records; ``segid_mode="helix"`` instead retains the
    former H/C helix SEGIDs (blank for models without SNUPY topology).
    """

    path: str | Path
    inter_body_bonds: Sequence[InterBodyBond] = field(default_factory=tuple)
    coordinate_scale: float = 1.0  # Internal and default output coordinates: nm.
    body_ids: Mapping[str, int] | None = field(default=None, kw_only=True)
    segid_mode: str = field(default="body", kw_only=True)

    def on_start(self, simulation: Any, context: Any) -> None:
        if self.segid_mode not in ("body", "helix"):
            raise ValueError("PDB segid_mode must be 'body' or 'helix'")
        bodies = simulation.system.bodies
        body_ids = _pdb_body_ids(tuple(bodies), self.body_ids)
        if sum(body.model.n_node for body in bodies.values()) > 99999:
            raise ValueError("Standard PDB supports at most 99,999 nodes; use MMCIFTopologyWriter")
        topologies = {name: _snupy_topology(body) for name, body in bodies.items()}
        if any(body.reconstruction is None for body in bodies.values()):
            raise RuntimeError("system must be reconstructed before PDB output")
        bonds = _combined_bonds(simulation.system, self.inter_body_bonds)
        path = Path(self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("REMARK   FMBD topology; coordinates are the initial reconstructed state\n")
            handle.write(f"REMARK   FMBD coordinates: internal nm multiplied by {self.coordinate_scale:g}\n")
            handle.write(f"REMARK 950 FMBD SEGID MODE {self.segid_mode}\n")
            handle.write("REMARK 950 FMBD BODY CHAIN MAP\n")
            first_atom = 1
            for chain_index, (name, body) in enumerate(bodies.items()):
                topology = topologies[name]
                chain = topology["chain_id"] if topology is not None else chr(ord("A") + chain_index % 26)
                body_id = body_ids[name]
                handle.write(f"REMARK 950 FMBD BODY CHAIN {chain:1s} {name}\n")
                handle.write(f"REMARK 950 FMBD BODY ID {body_id} CHAIN {chain} ATOMS {first_atom} {first_atom + body.model.n_node - 1}\n")
                handle.write(f"REMARK 950 FMBD BODY NAME {body_id} {name}\n")
                if topology is not None:
                    _write_helix_mapping(handle, body_id, topology["helix_id"], first_atom)
                first_atom += body.model.n_node
            serial = 1
            for chain_index, (name, body) in enumerate(bodies.items()):
                topology = topologies[name]
                chain = topology["chain_id"] if topology is not None else chr(ord("A") + chain_index % 26)
                resname = name[:3].upper().ljust(3, "X")
                xyz = body.reconstruction.x.detach().cpu().numpy() * self.coordinate_scale
                for index, (x, y, z) in enumerate(xyz):
                    x_field = _format_pdb_coordinate(float(x))
                    y_field = _format_pdb_coordinate(float(y))
                    z_field = _format_pdb_coordinate(float(z))
                    if topology is None:
                        record_atom, record_resname = "N", resname
                        resid, segid, element = (index % 9999) + 1, "", "N"
                    else:
                        record_atom = topology["atom_name"]
                        record_resname = "ET" if bool(topology["etbr_flag"][index]) else ("DO" if bool(topology["dox_flag"][index]) else str(topology["seq_node"][index]))
                        resid = int(topology["resid"][index])
                        segid = _snupy_segment_name(int(topology["helix_id"][index]))
                        element = topology["element"]
                    if self.segid_mode == "body":
                        segid = str(body_ids[name])
                    handle.write(
                        f"ATOM  {serial:5d} {record_atom:>4s} {record_resname[:3]:>3s} {chain}{resid:4d}    "
                        f"{x_field}{y_field}{z_field}{1.00:6.2f}{0.00:6.2f}      {segid:<4s}{element:>2s}\n"
                    )
                    serial += 1
                handle.write("TER\n")
            _write_conect_records(handle, bonds)
            handle.write("END\n")

    def on_step(self, simulation: Any, result: Any) -> None:
        return None

    def on_finish(self, simulation: Any) -> None:
        return None


@dataclass
class DCDTrajectoryWriter:
    """Stream frames to a journal and publish complete DCDs for live viewing.

    ``every`` controls integration sampling. ``publish_every`` controls how
    often the complete journal is copied to the public ``path``, counted in
    saved frames. Initial and final snapshots are always attempted. Readers
    can lock the public file without blocking integration: publication retries
    later and the private journal retains all frames. Set ``publish_every``
    higher for large trajectories to reduce snapshot copying costs.
    Coordinates use nm by default, matching PySNUPI coarse trajectories.
    Set coordinate_scale=10.0 on both PDB and DCD writers for Angstrom output.
    No MDAnalysis is required.
    """

    path: str | Path
    every: int = 500
    publish_every: int = 10
    coordinate_scale: float = 1.0
    _writer: Any = field(default=None, init=False, repr=False)
    _last_written_step: int | None = field(default=None, init=False, repr=False)
    _publication_locked: bool = field(default=False, init=False, repr=False)

    def on_start(self, simulation: Any, context: Any) -> None:
        if self.every <= 0:
            raise ValueError("DCD output interval must be positive")
        if self.publish_every <= 0:
            raise ValueError('DCD publication interval must be positive')
        from ._live_dcd import LiveDCDFile
        n_atoms = sum(body.model.n_node for body in simulation.system.bodies.values())
        self._writer = LiveDCDFile(self.path,n_atoms,float(context.dt)*self.every)
        self._publication_locked = False
        self._write(simulation, step=0)
        self._publish()

    def _write(self, simulation: Any, step: int) -> None:
        if self._writer is None:
            raise RuntimeError("DCD writer has not been initialized")
        xyz = np.concatenate([body.reconstruction.x.detach().cpu().numpy() for body in simulation.system.bodies.values()], axis=0)
        self._writer.append(xyz * self.coordinate_scale)
        self._last_written_step = step

    def _publish(self):
        published=self._writer.publish()
        if not published and not self._publication_locked:
            warnings.warn(f'DCD viewer locked {self.path}; retaining its last complete snapshot. '
                f'All frames continue in {self._writer.journal}. Publication will retry.',RuntimeWarning)
        self._publication_locked=not published
        return published

    def on_step(self, simulation: Any, result: Any) -> None:
        completed_step = result.context.step + 1
        if completed_step % self.every == 0:
            self._write(simulation, completed_step)
            if (self._writer.frame_count-1) % self.publish_every == 0:
                self._publish()

    def on_finish(self, simulation: Any) -> None:
        if self._writer is None:
            return
        final_step=getattr(simulation, 'last_completed_step', None) or 0
        if self._last_written_step != final_step:
            self._write(simulation, final_step)
        if not self._publish():
            complete=Path(self.path).with_name(Path(self.path).stem+'_complete.dcd')
            published=self._writer.publish(complete)
            recovered=complete if published else self._writer.journal
            warnings.warn(f'Final DCD snapshot remains locked; complete final trajectory '
                f'is available at {recovered}.',RuntimeWarning)
        self._writer = None
