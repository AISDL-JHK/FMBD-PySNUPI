"""Body identity survives PDB field limits and repeated SNUPY helix labels."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from FMBD.observer.trajectory import InterBodyBond, PDBTopologyWriter


def make_body(offset=0, topology=None):
    n_node = 2 if topology is None else len(topology["resid"])
    model = SimpleNamespace(
        n_node=n_node,
        connectivity=np.array([[0, 1]], dtype=int),
        metadata={} if topology is None else {"snupy_topology": topology},
    )
    xyz = torch.arange(n_node * 3, dtype=torch.float64).reshape(n_node, 3) / 10 + offset
    return SimpleNamespace(model=model, reconstruction=SimpleNamespace(x=xyz))


def write_pdb(path, bodies, **kwargs):
    sim = SimpleNamespace(system=SimpleNamespace(bodies=bodies))
    PDBTopologyWriter(path, **kwargs).on_start(sim, None)
    lines = path.read_text().splitlines()
    return lines, [line for line in lines if line.startswith("ATOM  ")]


@pytest.mark.parametrize("n_body", [47, 94, 128])
def test_numeric_segments_distinguish_bodies_with_repeated_chains(tmp_path, n_body):
    # All names also collide after the three-character residue-name truncation.
    bodies = {f"body{i}": make_body(i) for i in range(n_body)}
    links = [InterBodyBond("body0", 0, f"body{n_body - 1}", 1)]
    lines, atoms = write_pdb(tmp_path / "system.pdb", bodies, inter_body_bonds=links)
    assert [atom[72:76].strip() for atom in atoms] == [str(i) for i in range(n_body) for _ in range(2)]
    assert atoms[0][21] == atoms[52][21] == "A"
    assert len({atom[17:20] for atom in atoms}) == 1
    assert [int(atom[6:11]) for atom in atoms] == list(range(1, 2 * n_body + 1))
    assert lines.count("TER") == n_body
    assert f"REMARK 950 FMBD BODY ID {n_body - 1} CHAIN {atoms[-1][21]} ATOMS {2 * n_body - 1} {2 * n_body}" in lines
    assert f"CONECT{1:5d}{2:5d}{2 * n_body:5d}" in lines
    actual = [[float(atom[start:start + 8]) for start in (30, 38, 46)] for atom in atoms]
    expected = torch.cat([body.reconstruction.x for body in bodies.values()]).numpy()
    np.testing.assert_allclose(actual, expected, atol=5.e-4)


def test_numeric_segment_selection_in_mdanalysis(tmp_path):
    mda = pytest.importorskip("MDAnalysis")
    path = tmp_path / "system.pdb"
    write_pdb(path, {f"body{i}": make_body(i) for i in range(94)})
    universe = mda.Universe(str(path))
    assert len(universe.segments) == 94
    for body_id in (0, 26, 93):
        selection = universe.select_atoms(f"segid {body_id}")
        np.testing.assert_array_equal(selection.indices, [2 * body_id, 2 * body_id + 1])


@pytest.mark.parametrize("segid_mode", ["body", "helix"])
def test_snupy_sequence_and_helix_mapping_are_preserved(tmp_path, segid_mode):
    topology = dict(
        seq_node=np.array(["A", "T", "G", "C", "A", "T"]),
        helix_id=np.array([0, 0, 1001, 0, 1001, 1001]),
        resid=np.arange(101, 107),
        etbr_flag=np.array([False, True, False, False, False, False]),
        dox_flag=np.array([False, False, True, False, False, False]),
        chain_id="A", atom_name="P", element="P",
    )
    bodies = {name: make_body(i, topology) for i, name in enumerate(("u2", "u42"))}
    lines, atoms = write_pdb(tmp_path / "system.pdb", bodies,
                             body_ids={"u2": 2, "u42": 42}, segid_mode=segid_mode)
    for offset, body_id in ((0, 2), (6, 42)):
        block = atoms[offset:offset + 6]
        assert [atom[17:20].strip() for atom in block] == ["A", "ET", "DO", "C", "A", "T"]
        assert [int(atom[22:26]) for atom in block] == list(range(101, 107))
        assert all(atom[12:16].strip() == atom[76:78].strip() == "P" for atom in block)
        expected = [str(body_id)] * 6 if segid_mode == "body" else ["H0", "H0", "C1", "H0", "C1", "C1"]
        assert [atom[72:76].strip() for atom in block] == expected
    mapping = {}
    for line in lines:
        if line.startswith("REMARK 951 FMBD HELIX BODY "):
            fields = line.split()
            body_id, helix, start, stop = map(int, (fields[5], fields[7], fields[9], fields[10]))
            for serial in range(start, stop + 1):
                assert serial not in mapping
                mapping[serial] = (body_id, helix)
    assert mapping == {offset + i + 1: (body_id, helix)
                       for offset, body_id in ((0, 2), (6, 42))
                       for i, helix in enumerate(topology["helix_id"])}


def test_explicit_ids_retain_source_identity_and_fit_four_columns(tmp_path):
    _, atoms = write_pdb(tmp_path / "system.pdb", {"u42": make_body(), "u2": make_body()},
                         body_ids={"u2": np.int64(2), "u42": 9999})
    assert [atom[72:76].strip() for atom in atoms] == ["9999", "9999", "2", "2"]
    assert all(len(atom) == 78 and atom[76:78] == " N" for atom in atoms)


@pytest.mark.parametrize("body_ids", [
    {}, {"a": 0}, {"a": 0, "b": 1, "c": 2}, {"a": 0, "b": 0},
    {"a": -1, "b": 1}, {"a": 10000, "b": 1}, {"a": True, "b": 2},
    {"a": 1.0, "b": 2}, {"a": "1", "b": 2},
])
def test_invalid_identity_mapping_does_not_overwrite_existing_file(tmp_path, body_ids):
    path = tmp_path / "system.pdb"
    path.write_text("existing output")
    with pytest.raises(ValueError, match="body_ids"):
        write_pdb(path, {"a": make_body(), "b": make_body()}, body_ids=body_ids)
    assert path.read_text() == "existing output"


def test_legacy_generic_segid_and_invalid_mode(tmp_path):
    path = tmp_path / "system.pdb"
    _, atoms = write_pdb(path, {"a": make_body()}, segid_mode="helix")
    assert all(atom[72:76] == "    " for atom in atoms)
    with pytest.raises(ValueError, match="segid_mode"):
        write_pdb(path, {"a": make_body()}, segid_mode="invalid")
