"""NumPy/SciPy rigid-pose energy and periodic endpoint geometry.

This experiment-local scalar kernel transcribes the potentials used by
``../mc_fmbd_pair_[20261106_203709]/custom_potential.py`` and the installed
FMBD Debye-Huckel interaction.  It imports neither Torch nor the framework
and does not assemble nodal forces.  Coordinates and distances are nm;
returned energies are dimensionless U/kBT at the configured temperature.

For each unordered pair of identical units, the six corresponding forward
connector pairs and their six reversed columns are independent candidates.
Those twelve exact cross-body node pairs, and no entire attachment nodes,
are excluded from DH.  Internal deformation is retained by the runner but
is zero/frozen for this rigid reference kernel.

One immutable reference cKDTree is shared by all identical units.  A's
rotated nodes are transformed into B's body frame before querying this
tree.  Energy evaluation enumerates only cross-node pairs within the DH
cutoff and never allocates an n_node by n_node distance matrix.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from scipy.spatial import cKDTree


FORWARD_BINDING_PAIRS = np.array(
    [(146, 0), (293, 147), (440, 294), (587, 441),
     (729, 588), (871, 730)], dtype=np.int64)


def minimum_image(displacement, box_nm):
    """Minimum-image displacement(s) for a cubic periodic box."""
    displacement = np.asarray(displacement, dtype=np.float64)
    box_nm = float(box_nm)
    return displacement - box_nm * np.rint(displacement / box_nm)


def c3_switch(distance_nm, inner_nm, outer_nm):
    """Seventh-degree switch with three vanishing endpoint derivatives.

    On z=(r-inner)/(outer-inner) in [0,1], the factored polynomial is
    (1-z)^4 * (1 + 4z + 10z^2 + 20z^3).  Clipping gives one below the
    switch-on radius and zero from the outer cutoff.
    """
    z = np.clip((np.asarray(distance_nm) - inner_nm) /
                (outer_nm - inner_nm), 0.0, 1.0)
    return (1.0-z)**4 * (1.0 + z*(4.0 + z*(10.0 + 20.0*z)))


class EnergyKernel:
    """Scalar capture + calibrated Morse + force-consistent DH energy.

    ``local_nodes`` is the shared (n_node, 3) reference geometry.  The
    parameter dictionaries accept the original runtime_interactions.json
    ``binding`` and ``DH`` entries.  Derived DH constants may optionally
    be supplied using the names in parameters_and_values.json.

    DH uses V(r)=A exp(-kappa*r)/r and U=V(r)-V(rc) for r_min<=r<=rc.
    Below r_min its linear continuation is
    V(r_min)-V(rc)+F(r_min)*(r_min-r), preserving the capped radial force.
    Above rc it is zero.  The r<1e-12 directional regularization in the
    framework affects only an immaterial sub-picometer interval; this
    scalar energy retains the same linear continuation through r=0.

    The chosen center image is sufficient for every interacting pair when
    L > 4*radius + 2*cutoff.  This is checked here; the 5000 nm experiment
    box is much larger than the units.  Exact nearest-node diagnostics are
    evaluated only for nearby pairs; far pairs retain a rigorous enclosing
    sphere lower bound in ``system_metrics``.
    """

    binding_threshold_nm = 5.0

    def __init__(self, local_nodes, binding_parameters, dh_parameters, box_nm):
        self.local_nodes_nm = np.asarray(local_nodes, dtype=np.float64).copy()
        if (self.local_nodes_nm.ndim != 2 or
                self.local_nodes_nm.shape[1] != 3 or
                len(self.local_nodes_nm) == 0 or
                not np.isfinite(self.local_nodes_nm).all()):
            raise ValueError("local_nodes must be finite and have shape (n_node,3)")
        self.local_nodes_nm.setflags(write=False)
        self.n_node = len(self.local_nodes_nm)
        self.box_nm = float(box_nm)
        if not math.isfinite(self.box_nm) or self.box_nm <= 0:
            raise ValueError("box_nm must be finite and positive")
        self.radius_nm = float(np.linalg.norm(self.local_nodes_nm, axis=1).max())
        self.maxradius = self.radius_nm
        self._reference_tree = cKDTree(self.local_nodes_nm)

        bp = dict(binding_parameters)
        dp = dict(dh_parameters)
        self.binding_pairs = self._binding_pairs(bp.get("pairs"))
        if np.any(self.binding_pairs < 0) or np.any(self.binding_pairs >= self.n_node):
            raise IndexError("binding node index outside reference geometry")
        if len(np.unique(self.binding_pairs, axis=0)) != len(self.binding_pairs):
            raise ValueError("duplicate binding candidate would double-count energy")
        self.binding_pairs.setflags(write=False)
        self.n_binding = len(self.binding_pairs)
        self._bind_a = self.binding_pairs[:, 0]
        self._bind_b = self.binding_pairs[:, 1]

        self.temperature_K = float(bp.get("temperature", dp.get("temperature", 300.0)))
        if not math.isfinite(self.temperature_K) or self.temperature_K <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isclose(float(dp.get("temperature", self.temperature_K)),
                            self.temperature_K, rel_tol=1e-12):
            raise ValueError("binding and DH temperatures must agree")
        self.kbt_pN_nm = 0.013806504 * self.temperature_K
        self._capture_rest = self._parameter(bp.get("rest_distance_nm", 0.38), "capture rest")
        self._capture_width = self._parameter(bp.get("width_nm", 1.0), "capture width")
        self._capture_depth = self._parameter(bp.get("depth_kbt", 8.0), "capture depth")
        self._capture_amplitude = np.expm1(self._capture_depth)
        self.capture_switch_on_nm = float(bp.get("switch_on_nm", 4.0))
        self.capture_cutoff_nm = float(bp.get("cutoff_nm", 6.0))
        self._validate_switch(self.capture_switch_on_nm, self.capture_cutoff_nm, "capture")
        if (np.any(self._capture_rest < 0) or
                np.any(self._capture_rest >= self.capture_switch_on_nm) or
                np.any(self._capture_width <= 0) or
                np.any(self._capture_depth < 0) or
                not np.isfinite(self._capture_amplitude).all()):
            raise ValueError("invalid capture rest, width, or depth")

        dock = bp.get("docking")
        self._docking = dock is not None
        if self._docking:
            if not isinstance(dock, Mapping):
                raise TypeError("docking must be a parameter mapping or None")
            self._dock_rest = self._parameter(dock["rest_distance_nm"], "docking rest")
            self._dock_depth = self._parameter(dock.get("depth_kbt", 8.0), "docking depth")
            self._dock_alpha = self._parameter(dock.get("inverse_range_nm", 3.0), "docking inverse range")
            self.docking_switch_on_nm = float(dock.get("switch_on_nm", 1.0))
            self.docking_cutoff_nm = float(dock.get("cutoff_nm", 2.0))
            self._validate_switch(self.docking_switch_on_nm, self.docking_cutoff_nm, "docking")
            if (self.docking_cutoff_nm > self.capture_cutoff_nm or
                    np.any(self._dock_rest < 0) or
                    np.any(self._dock_rest >= self.docking_switch_on_nm) or
                    np.any(self._dock_depth < 0) or np.any(self._dock_alpha <= 0)):
                raise ValueError("invalid docking rest, depth, range, or cutoff")

        self.charge_e = float(dp.get("charge", dp.get("charge_e", 0.7)))
        self.relative_permittivity = float(dp.get("relative_permittivity", 80.0))
        self.magnesium_mM = float(dp.get("magnesium_mM", dp.get("Mg_mM", 20.0)))
        if (not math.isfinite(self.charge_e) or
                not math.isfinite(self.relative_permittivity) or
                not math.isfinite(self.magnesium_mM) or
                self.relative_permittivity <= 0 or self.magnesium_mM <= 0):
            raise ValueError("invalid DH charge, permittivity, or magnesium")
        # These are the precise unit conversions in FMBD's DH implementation.
        eps0 = 8.854187817e-12 * (6.24150934e18)**2 * 1.0e-30
        ionic_strength = 3.0 * self.magnesium_mM * 1.0e-27
        derived_lambda = math.sqrt(eps0*self.relative_permittivity*self.kbt_pN_nm /
                                   (2.0*6.02214076e23*ionic_strength))
        self.debye_length_nm = float(dp.get("debye_length_nm", derived_lambda))
        self.kappa_per_nm = float(dp.get("kappa_per_nm", 1.0/self.debye_length_nm))
        self.dh_prefactor_pN_nm2 = float(dp.get(
            "prefactor_pN_nm2", self.charge_e**2/(4.0*math.pi*eps0*self.relative_permittivity)))
        self.dh_cutoff_nm = float(dp.get("cutoff_nm", self.debye_length_nm*float(dp.get("cutoff_multiplier", 4.0))))
        self.dh_minimum_distance_nm = float(dp.get("minimum_distance_nm", dp.get("min_distance", 0.2)))
        if (not np.isfinite([self.debye_length_nm, self.kappa_per_nm,
                             self.dh_prefactor_pN_nm2, self.dh_cutoff_nm,
                             self.dh_minimum_distance_nm]).all() or
                min(self.debye_length_nm, self.kappa_per_nm,
                    self.dh_cutoff_nm, self.dh_minimum_distance_nm) <= 0 or
                self.dh_prefactor_pN_nm2 < 0 or
                self.dh_minimum_distance_nm >= self.dh_cutoff_nm):
            raise ValueError("invalid derived DH constants")
        if not dp.get("apply_force_cutoff", True):
            raise ValueError("this scalar kernel requires the configured finite DH cutoff")
        if len(dp.get("excluded_nodes_a", ())) or len(dp.get("excluded_nodes_b", ())):
            raise ValueError("whole-node DH exclusions are not part of this experiment")
        excluded = np.asarray(dp.get("excluded_pairs", self.binding_pairs), dtype=np.int64)
        if excluded.size == 0:
            excluded = np.empty((0, 2), dtype=np.int64)
        if excluded.ndim != 2 or excluded.shape[1] != 2:
            raise ValueError("DH excluded_pairs must have shape (N,2)")
        if np.any(excluded < 0) or np.any(excluded >= self.n_node):
            raise IndexError("DH excluded pair index outside reference geometry")
        self.dh_excluded_pairs = np.unique(excluded, axis=0)
        self._excluded_keys = np.unique(excluded[:, 0]*self.n_node + excluded[:, 1])
        expected_keys = np.unique(self._bind_a*self.n_node + self._bind_b)
        if not np.array_equal(self._excluded_keys, expected_keys):
            raise ValueError("DH exclusions must be exactly the eligible binding node pairs")
        rmin = self.dh_minimum_distance_nm
        A, k = self.dh_prefactor_pN_nm2, self.kappa_per_nm
        self._dh_cutoff_energy_pN_nm = A*math.exp(-k*self.dh_cutoff_nm)/self.dh_cutoff_nm
        self.dh_force_cap_pN = A*math.exp(-k*rmin)*(k/rmin + 1.0/rmin**2)
        self.cutoff_nm = max(self.capture_cutoff_nm, self.dh_cutoff_nm)
        self.cutoff = self.cutoff_nm
        self.center_cutoff_nm = 2.0*self.radius_nm + self.cutoff_nm
        if self.box_nm <= 4.0*self.radius_nm + 2.0*self.cutoff_nm:
            raise ValueError("box too small for a unique interacting body-center image")
        self.cache_skin_nm = 2.0
        self._pair_cache = {}
        self.cache_rebuilds = 0
        self.cache_hits = 0

    @staticmethod
    def _validate_switch(inner, outer, name):
        if not (math.isfinite(inner) and math.isfinite(outer) and 0 < inner < outer):
            raise ValueError(f"{name} requires finite 0 < switch-on < cutoff")

    @staticmethod
    def _binding_pairs(rows):
        if rows is None:
            forward = FORWARD_BINDING_PAIRS
            return np.concatenate((forward, forward[:, ::-1])).copy()
        rows = list(rows)
        if not rows:
            raise ValueError("binding pairs must not be empty")
        if len(rows[0]) == 4:
            name_a, _, name_b, _ = rows[0]
            pairs = []
            for a, ia, b, ib in rows:
                if (a, b) == (name_a, name_b):
                    pairs.append((ia, ib))
                elif (a, b) == (name_b, name_a):
                    pairs.append((ib, ia))
                else:
                    raise ValueError("binding rows must describe the same two unit types")
        elif len(rows[0]) == 2:
            pairs = rows
        else:
            raise ValueError("binding rows require two indices or four body/node fields")
        arr = np.asarray(pairs, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("binding pairs must have shape (N,2)")
        if len(arr) == 6:
            arr = np.concatenate((arr, arr[:, ::-1]))
        return arr

    def _parameter(self, value, name):
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 1 and len(arr)*2 == self.n_binding:
            arr = np.tile(arr, 2)
        try:
            arr = np.broadcast_to(arr, (self.n_binding,)).copy()
        except ValueError as exc:
            raise ValueError(f"{name} must be scalar or one value per binding pair") from exc
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} must be finite")
        return arr

    def minimage(self, displacement):
        return minimum_image(displacement, self.box_nm)

    def _pair_frame(self, ca, Ra, cb, Rb):
        """A nodes in B's reference frame, using B's nearest center image."""
        shift = self.minimage(np.asarray(cb)-np.asarray(ca))
        return (self.local_nodes_nm @ np.asarray(Ra).T - shift) @ np.asarray(Rb), shift

    def binding_distances(self, ca, Ra, cb, Rb):
        """Distances in the preserved candidate order: forward then reverse."""
        shift = self.minimage(np.asarray(cb)-np.asarray(ca))
        delta = (self.local_nodes_nm[self._bind_b] @ np.asarray(Rb).T + shift -
                 self.local_nodes_nm[self._bind_a] @ np.asarray(Ra).T)
        return np.linalg.norm(delta, axis=1)

    def _binding_components(self, distance):
        s = c3_switch(distance, self.capture_switch_on_nm, self.capture_cutoff_nm)
        gaussian = np.exp(-0.5*((distance-self._capture_rest)/self._capture_width)**2)
        capture = -float(np.log1p(self._capture_amplitude*gaussian*s).sum())
        docking = 0.0
        if self._docking:
            sd = c3_switch(distance, self.docking_switch_on_nm, self.docking_cutoff_nm)
            e = np.exp(-self._dock_alpha*(distance-self._dock_rest))
            docking = float((self._dock_depth*(e*e-2.0*e)*sd).sum())
        return capture, docking

    def dh_energy_at_distances(self, distances_nm):
        """Shifted DH U/kBT per eligible distance, including the linear core."""
        raw = np.asarray(distances_nm, dtype=np.float64)
        r = np.maximum(raw, self.dh_minimum_distance_nm)
        value = (self.dh_prefactor_pN_nm2*np.exp(-self.kappa_per_nm*r)/r -
                 self._dh_cutoff_energy_pN_nm +
                 self.dh_force_cap_pN*np.maximum(self.dh_minimum_distance_nm-raw, 0.0))
        return np.where(raw <= self.dh_cutoff_nm, value/self.kbt_pN_nm, 0.0)

    def _dh_candidate_pairs(self, query_points, search_radius_nm):
        """Tree-built eligible node index pairs, without a dense distance table."""
        neighbors = self._reference_tree.query_ball_point(
            query_points, search_radius_nm, return_sorted=False)
        counts = np.fromiter((len(ids) for ids in neighbors), dtype=np.int64,
                             count=self.n_node)
        total = int(counts.sum())
        if total == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        ia = np.repeat(np.arange(self.n_node, dtype=np.int64), counts)
        ib = np.concatenate(neighbors).astype(np.int64, copy=False)
        keys = ia*self.n_node + ib
        keep = ~np.isin(keys, self._excluded_keys, assume_unique=True)
        return ia[keep], ib[keep]

    def _dh_energy(self, query_points):
        ia, ib = self._dh_candidate_pairs(query_points, self.dh_cutoff_nm)
        distance = np.linalg.norm(query_points[ia]-self.local_nodes_nm[ib], axis=1)
        return float(self.dh_energy_at_distances(distance).sum()), len(distance)

    def pair_energy_components(self, ca, Ra, cb, Rb):
        """Return capture, docking, DH and total energies, all in kBT."""
        shift = self.minimage(np.asarray(cb)-np.asarray(ca))
        if float(shift@shift) > self.center_cutoff_nm**2:
            return dict(capture_kbt=0.0, docking_kbt=0.0, dh_kbt=0.0,
                        total_kbt=0.0, dh_pair_count=0)
        distance = self.binding_distances(ca, Ra, cb, Rb)
        capture, docking = self._binding_components(distance)
        query_points = (self.local_nodes_nm @ np.asarray(Ra).T - shift) @ np.asarray(Rb)
        dh, count = self._dh_energy(query_points)
        return dict(capture_kbt=capture, docking_kbt=docking, dh_kbt=dh,
                    total_kbt=capture+docking+dh, dh_pair_count=count)

    def pair_energy(self, ca, Ra, cb, Rb):
        """Dimensionless U/kBT for one unordered rigid-body pair."""
        return self.pair_energy_components(ca, Ra, cb, Rb)["total_kbt"]

    def clear_pair_cache(self):
        """Discard optional indexed Verlet lists; scalar energy is unchanged."""
        self._pair_cache.clear()

    def pair_energy_indexed(self, i, j, centers_nm, rotations):
        """U/kBT with a safe 2 nm Verlet list keyed by unordered body indices.

        Each list contains eligible DH node pairs within rc+skin at its
        reference poses.  At every evaluation, the largest actual node
        displacement from each reference pose is measured, including the
        minimum-image center displacement and rotation.  Rebuild occurs
        when their sum exceeds skin.  The triangle inequality therefore
        prevents an omitted pair from entering rc while a list is reused.

        A rejected DMC proposal may leave its list in the cache.  This is
        valid: every later pose, including a restored old pose, is checked
        against those cached reference poses before reusing the list.  No
        proposal acceptance information is needed here.  Binding distances
        are always recomputed for every candidate, independently of DH.
        """
        i, j = int(i), int(j)
        if i == j:
            raise ValueError("pair energy requires distinct body indices")
        if i > j:
            i, j = j, i
        ca, cb = np.asarray(centers_nm[i]), np.asarray(centers_nm[j])
        Ra, Rb = np.asarray(rotations[i]), np.asarray(rotations[j])
        shift = self.minimage(cb-ca)
        if float(shift@shift) > self.center_cutoff_nm**2:
            return 0.0
        rel_a = self.local_nodes_nm @ Ra.T
        rel_b = self.local_nodes_nm @ Rb.T
        distance_binding = np.linalg.norm(
            rel_b[self._bind_b]+shift-rel_a[self._bind_a], axis=1)
        capture, docking = self._binding_components(distance_binding)
        key = (i, j)
        cached = self._pair_cache.get(key)
        rebuild = cached is None
        if cached is not None:
            motion_a = rel_a-cached["rel_a"] + self.minimage(ca-cached["ca"])
            motion_b = rel_b-cached["rel_b"] + self.minimage(cb-cached["cb"])
            moved_a = math.sqrt(float(np.einsum("ij,ij->i", motion_a, motion_a).max()))
            moved_b = math.sqrt(float(np.einsum("ij,ij->i", motion_b, motion_b).max()))
            rebuild = moved_a+moved_b > self.cache_skin_nm
        if rebuild:
            query_points = (rel_a-shift) @ Rb
            ia, ib = self._dh_candidate_pairs(
                query_points, self.dh_cutoff_nm+self.cache_skin_nm)
            cached = dict(ca=ca.copy(), cb=cb.copy(), rel_a=rel_a.copy(),
                          rel_b=rel_b.copy(), ia=ia, ib=ib)
            self._pair_cache[key] = cached
            self.cache_rebuilds += 1
        else:
            self.cache_hits += 1
        ia, ib = cached["ia"], cached["ib"]
        delta = rel_b[ib]+shift-rel_a[ia]
        distance = np.linalg.norm(delta, axis=1)
        dh = float(self.dh_energy_at_distances(distance).sum())
        return capture+docking+dh

    def pair_metrics(self, ca, Ra, cb, Rb):
        """Nearest physical node pair and nearest eligible connector pair.

        Node indices are zero based in argument order A/B.  Connector index
        refers to ``binding_pairs`` and ``binding_distances12``.  The latter
        name is retained for the current twelve-candidate experiment; its
        array length follows the supplied candidate list.
        """
        query_points, shift = self._pair_frame(ca, Ra, cb, Rb)
        nearest, node_b = self._reference_tree.query(query_points, k=1)
        node_a = int(np.argmin(nearest))
        distance = self.binding_distances(ca, Ra, cb, Rb)
        k = int(np.argmin(distance))
        return dict(min_node_nm=float(nearest[node_a]),
                    node_indices=[node_a, int(node_b[node_a])],
                    min_binding_nm=float(distance[k]), binding_pairindex=k,
                    binding_node_indices=self.binding_pairs[k].tolist(),
                    binding_distances12=distance,
                    center_nm=float(np.linalg.norm(shift)))

    def nearby_body_pairs(self, centers_nm, padding_nm=None):
        """Unordered body pairs whose enclosing spheres can approach padding.

        The 38-body center calculation allocates only a B-by-B scalar table,
        never a node-pair table.  Default padding is the largest force range.
        """
        centers = np.asarray(centers_nm, dtype=np.float64)
        if centers.ndim != 2 or centers.shape[1] != 3:
            raise ValueError("centers_nm must have shape (B,3)")
        i, j = np.triu_indices(len(centers), 1)
        delta = self.minimage(centers[j]-centers[i])
        reach = 2.0*self.radius_nm + (self.cutoff_nm if padding_nm is None else float(padding_nm))
        keep = np.einsum("ij,ij->i", delta, delta) <= reach**2
        return np.column_stack((i[keep], j[keep])).astype(np.int64, copy=False)

    def system_energy(self, centers_nm, rotations):
        """Sum each unordered interacting body pair once, in kBT."""
        return float(sum(self.pair_energy(centers_nm[i], rotations[i], centers_nm[j], rotations[j])
                         for i, j in self.nearby_body_pairs(centers_nm)))

    def body_energy(self, index, centers_nm, rotations):
        """Energy terms incident to one body, for a single-body DMC move."""
        centers = np.asarray(centers_nm)
        delta = self.minimage(centers-centers[index])
        neighbors = np.flatnonzero(np.einsum("ij,ij->i", delta, delta) <= self.center_cutoff_nm**2)
        return float(sum(self.pair_energy(centers[index], rotations[index], centers[j], rotations[j])
                         for j in neighbors if j != index))

    def system_metrics(self, centers_nm, rotations, contact_nm=5.0):
        """Scan nearby unit pairs and declare only actual compatible contact.

        ``contact`` and ``binding_contact`` require an evaluated matching
        connector distance <= contact_nm.  ``min_node_nm`` includes every
        physical node, including nodes ineligible to bind.  Far enclosing
        sphere gaps enter conservative_gap_nm only; they never set contact.
        ``min_*`` distances are minima among evaluated nearby pairs, and may
        be infinity if all centers lie beyond the interaction neighborhood.
        """
        centers = np.asarray(centers_nm, dtype=np.float64)
        rotations = np.asarray(rotations, dtype=np.float64)
        n = len(centers)
        if centers.shape != (n, 3) or rotations.shape != (n, 3, 3):
            raise ValueError("expected centers (B,3) and rotations (B,3,3)")
        i, j = np.triu_indices(n, 1)
        delta = self.minimage(centers[j]-centers[i])
        center_distance = np.linalg.norm(delta, axis=1)
        bounds = center_distance - 2.0*self.radius_nm
        reach = 2.0*self.radius_nm + max(self.cutoff_nm, float(contact_nm))
        nearby = np.flatnonzero(center_distance <= reach)
        result = dict(contact=False, binding_contact=False,
                      min_node_nm=float("inf"), min_pair=None, min_node_indices=None,
                      min_binding_nm=float("inf"), min_binding_pair=None,
                      min_binding_pairindex=None, min_binding_node_indices=None,
                      min_center_nm=float("inf"), min_center_pair=None,
                      conservative_gap_nm=float("inf"), exact_pairs=len(nearby),
                      exact_pair_details=[])
        if len(center_distance):
            kc = int(np.argmin(center_distance))
            result.update(min_center_nm=float(center_distance[kc]),
                          min_center_pair=[int(i[kc]), int(j[kc])])
        for k in nearby:
            a, b = int(i[k]), int(j[k])
            detail = self.pair_metrics(centers[a], rotations[a], centers[b], rotations[b])
            bounds[k] = detail["min_node_nm"]
            detail["pair"] = [a, b]
            result["exact_pair_details"].append(detail)
            if detail["min_node_nm"] < result["min_node_nm"]:
                result.update(min_node_nm=detail["min_node_nm"], min_pair=[a, b],
                              min_node_indices=detail["node_indices"])
            if detail["min_binding_nm"] < result["min_binding_nm"]:
                result.update(min_binding_nm=detail["min_binding_nm"],
                              min_binding_pair=[a, b],
                              min_binding_pairindex=detail["binding_pairindex"],
                              min_binding_node_indices=detail["binding_node_indices"])
        if len(bounds):
            result["conservative_gap_nm"] = float(bounds.min())
        result["contact"] = result["binding_contact"] = bool(result["min_binding_nm"] <= contact_nm)
        return result

    diagnostics = system_metrics

    def metadata(self):
        """JSON-friendly physical constants and geometry conventions."""
        return dict(implementation="NumPy/SciPy scalar energy; immutable reference cKDTree",
                    energy_units="kBT", temperature_K=self.temperature_K,
                    box_nm=self.box_nm, n_node=self.n_node, radius_nm=self.radius_nm,
                    cutoff_nm=self.cutoff_nm, center_cutoff_nm=self.center_cutoff_nm,
                    binding_pairs=self.binding_pairs.tolist(),
                    binding_threshold_nm=self.binding_threshold_nm,
                    dh_excluded_pairs=self.dh_excluded_pairs.tolist(),
                    debye_length_nm=self.debye_length_nm, kappa_per_nm=self.kappa_per_nm,
                    prefactor_pN_nm2=self.dh_prefactor_pN_nm2,
                    dh_cutoff_nm=self.dh_cutoff_nm,
                    minimum_distance_nm=self.dh_minimum_distance_nm,
                    force_cap_pN=self.dh_force_cap_pN,
                    dh_energy="V(r)-V(rc), linear continuation below r_min",
                    indexed_verlet_skin_nm=self.cache_skin_nm,
                    indexed_verlet_rebuild_rule="max actual node motion A + max actual node motion B > skin",
                    pbc="Minimum-image body origins; rotate A into fixed B-reference tree",
                    contact="Actual corresponding connector endpoint distance <= 5 nm")
