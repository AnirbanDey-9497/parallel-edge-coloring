#!/usr/bin/env python3
"""Convert a volume mesh to its dual graph (cells = vertices, shared faces =
edges) in ecolor's .bin format (or a text edge list).

  python3 scripts/mesh_to_dual.py MESH OUT.bin   [or OUT.txt]

MESH formats:
  AFLR3 UGRID (NASA grids, e.g. Benchmark Supercritical Wing):
      .ugrid (ASCII), .b8.ugrid / .b4.ugrid (big-endian binary),
      .lb8.ugrid / .lb4.ugrid (little-endian), .r8 / .lr8 / .r4 / .lr4
      (Fortran unformatted), read by the built-in reader (no meshio needed)
  anything else meshio can read (.vtk, .vtu, .msh, .cgns with h5py, ...)

Faces: tetrahedra use all node triples (ordering-free); prisms and hexes use
the standard (VTK/UGRID) node order. Pyramids are tried two ways and the one
that leaves fewer unmatched faces is kept:
  ugrid : AFLR3/UGRID convention, apex = node 3, base = nodes 1-4-5-2
  vtk   : VTK convention, base = nodes 1-2-3-4, apex = node 5
  geom  : geometric (apex = node whose removal leaves the most coplanar four,
          base ordered by angle), independent of any convention

Self-check: faces seen once are boundary faces. For UGRID input their count
must equal the boundary triangles + quads stored in the file; a mismatch means
some face definitions disagree with the file's node ordering, and is reported.
"""
import os
import struct
import sys

import numpy as np


# ----------------------------------------------------------------- UGRID ----
def _ugrid_kind(fn):
    low = fn.lower()
    for suf, kind in [(".lb8.ugrid", ("<", 8, False)), (".b8.ugrid", (">", 8, False)),
                      (".lb4.ugrid", ("<", 4, False)), (".b4.ugrid", (">", 4, False)),
                      (".lr8.ugrid", ("<", 8, True)), (".r8.ugrid", (">", 8, True)),
                      (".lr4.ugrid", ("<", 4, True)), (".r4.ugrid", (">", 4, True))]:
        if low.endswith(suf):
            return kind
    if low.endswith(".ugrid"):
        return "ascii"
    return None


def _strip_fortran_records(raw, end):
    out, pos = [], 0
    while pos + 4 <= len(raw):
        (n,) = struct.unpack(end + "i", raw[pos:pos + 4])
        out.append(raw[pos + 4:pos + 4 + n])
        pos += n + 8
    return b"".join(out)


def read_ugrid(fn):
    kind = _ugrid_kind(fn)
    if kind == "ascii":
        vals = np.array(open(fn).read().split(), dtype=np.float64)
        hdr = vals[:7].astype(np.int64)
        nn, ntri, nquad, ntet, npyr, nprz, nhex = hdr
        pos = 7
        xyz = vals[pos:pos + 3 * nn].reshape(nn, 3)
        pos += 3 * nn
        ints = vals[pos:].astype(np.int64)
    else:
        end, rsize, fortran = kind
        raw = open(fn, "rb").read()
        if fortran:
            raw = _strip_fortran_records(raw, end)
        hdr = np.frombuffer(raw, dtype=end + "i4", count=7).astype(np.int64)
        nn, ntri, nquad, ntet, npyr, nprz, nhex = hdr
        off = 28
        xyz = np.frombuffer(raw, dtype=end + ("f8" if rsize == 8 else "f4"), count=3 * nn,
                            offset=off).reshape(nn, 3).astype(np.float64)
        off += 3 * nn * rsize
        ints = np.frombuffer(raw, dtype=end + "i4", offset=off).astype(np.int64)
    print(f"UGRID header: nodes={nn} tri={ntri} quad={nquad} tet={ntet} pyr={npyr} "
          f"prism={nprz} hex={nhex}")
    p = 0

    def take(count, width):
        nonlocal p
        a = ints[p:p + count * width].reshape(count, width) - 1  # 1-based -> 0-based
        p += count * width
        return a

    tri = take(ntri, 3)
    quad = take(nquad, 4)
    p += ntri + nquad  # surface ids
    cells = {"tetra": take(ntet, 4), "pyramid": take(npyr, 5), "wedge": take(nprz, 6),
             "hexahedron": take(nhex, 8)}
    if p > len(ints):
        sys.exit(f"UGRID file shorter than its header says ({p} > {len(ints)} ints)")
    return xyz, cells, ntri + nquad


def read_any(fn):
    if _ugrid_kind(fn):
        return read_ugrid(fn)
    import meshio
    m = meshio.read(fn)
    cells = {}
    nbnd = 0
    for b in m.cells:
        if b.type in ("tetra", "pyramid", "wedge", "hexahedron"):
            cells[b.type] = np.vstack([cells[b.type], b.data]) if b.type in cells else b.data
        elif b.type in ("triangle", "quad"):
            nbnd += len(b.data)
    return np.asarray(m.points, dtype=np.float64), cells, (nbnd if nbnd else None)


# ----------------------------------------------------------------- faces ----
WEDGE = [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
HEX = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
TET = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)]


def pyramid_faces(conn, xyz):
    """Geometric, ordering-free pyramid faces: returns (base quads, side tris)."""
    P = xyz[conn]                                    # (k,5,3)
    k = len(conn)
    best = np.zeros(k, dtype=np.int64)
    bestv = np.full(k, np.inf)
    for a in range(5):
        rest = [i for i in range(5) if i != a]
        q = P[:, rest]                               # (k,4,3)
        v = np.abs(np.einsum("ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]),
                             q[:, 3] - q[:, 0]))
        scale = np.linalg.norm(q[:, 1] - q[:, 0], axis=1) ** 3 + 1e-300
        v = v / scale
        upd = v < bestv
        best[upd], bestv[upd] = a, v[upd]
    apex = conn[np.arange(k), best]
    mask = np.ones((k, 5), bool)
    mask[np.arange(k), best] = False
    base = conn[mask].reshape(k, 4)
    # order base nodes by angle around their centroid, in the base plane
    B = xyz[base]
    c = B.mean(axis=1, keepdims=True)
    nrm = np.cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0])
    u = B[:, 0] - c[:, 0]
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-300
    w = np.cross(nrm, u)
    w /= np.linalg.norm(w, axis=1, keepdims=True) + 1e-300
    d = B - c
    ang = np.arctan2(np.einsum("ijk,ik->ij", d, w), np.einsum("ijk,ik->ij", d, u))
    order = np.argsort(ang, axis=1)
    base = np.take_along_axis(base, order, axis=1)
    tris = [np.stack([apex, base[:, i], base[:, (i + 1) % 4]], axis=1) for i in range(4)]
    return base, tris


def pyramid_faces_conv(conn, apex_i, base_i):
    apex = conn[:, apex_i]
    base = conn[:, base_i]
    tris = [np.stack([apex, base[:, i], base[:, (i + 1) % 4]], axis=1) for i in range(4)]
    return base, tris


PYR_METHODS = {
    "ugrid": lambda c, x: pyramid_faces_conv(c, 2, [0, 3, 4, 1]),
    "vtk": lambda c, x: pyramid_faces_conv(c, 4, [0, 1, 2, 3]),
    "geom": pyramid_faces,
}


def dual_edges(xyz, cells, pyr_method="geom"):
    keys, owners, types = [], [], []
    base_id = 0
    for typ in ("tetra", "pyramid", "wedge", "hexahedron"):
        conn = cells.get(typ)
        if conn is None or len(conn) == 0:
            continue
        ids = base_id + np.arange(len(conn))
        if typ == "pyramid":
            quads, tris = PYR_METHODS[pyr_method](conn, xyz)
            faces = [quads] + tris
        else:
            pattern = {"tetra": TET, "wedge": WEDGE, "hexahedron": HEX}[typ]
            faces = [conn[:, list(f)] for f in pattern]
        for fv in faces:
            fv = np.sort(fv, axis=1)
            if fv.shape[1] == 3:
                fv = np.hstack([np.full((len(fv), 1), -1), fv])
            keys.append(fv)
            owners.append(ids)
            types.append(np.full(len(ids), ["tetra", "pyramid", "wedge", "hexahedron"].index(typ),
                                 dtype=np.int8))
        base_id += len(conn)
    K = np.vstack(keys)
    O = np.concatenate(owners)
    T = np.concatenate(types)
    order = np.lexsort(K.T[::-1])
    K, O, T = K[order], O[order], T[order]
    same = np.all(K[1:] == K[:-1], axis=1)
    triple = same[1:] & same[:-1]
    n_triple = int(triple.sum())
    n_faces = len(K)
    n_interior = int(same.sum())
    n_boundary = n_faces - 2 * n_interior
    edges = np.stack([O[:-1][same], O[1:][same]], axis=1)
    # unmatched faces by owning cell type
    paired = np.zeros(n_faces, bool)
    paired[:-1] |= same
    paired[1:] |= same
    by_type = np.bincount(T[~paired], minlength=4)
    return base_id, edges, n_boundary, n_triple, by_type


def main(inp, out):
    xyz, cells, nbnd_file = read_any(inp)
    has_pyr = cells.get("pyramid") is not None and len(cells["pyramid"]) > 0
    best = None
    for method in (["ugrid", "geom", "vtk"] if has_pyr else ["geom"]):
        n, E, nb, ntrip, by_type = dual_edges(xyz, cells, method)
        bad = ntrip * 3 + (abs(nb - nbnd_file) if nbnd_file is not None else nb)
        if has_pyr:
            print(f"pyramids as '{method}': {nb} unmatched faces "
                  f"(tet {by_type[0]}, pyr {by_type[1]}, prism {by_type[2]}, hex {by_type[3]}), "
                  f"{ntrip} faces shared by >2 cells")
        if best is None or bad < best[0]:
            best = (bad, method, n, E, nb, ntrip)
        if nbnd_file is not None and nb == nbnd_file and ntrip == 0:
            break
    _, method, n, E, nb, ntrip = best
    if has_pyr:
        print(f"using pyramid convention '{method}'")
    if ntrip:
        sys.exit(f"ERROR: {ntrip} faces shared by more than two cells (non-conforming mesh)")
    print(f"{n} cells, {len(E)} interior faces (dual edges), {nb} boundary faces")
    if nbnd_file is not None:
        if nb == nbnd_file:
            print(f"self-check OK: boundary faces = {nb} = boundary triangles+quads in file")
        else:
            print(f"WARNING: {nb} unmatched faces but the file lists {nbnd_file} boundary "
                  "faces: some face definitions may not match this file's node ordering")
    deg = np.bincount(E.ravel(), minlength=n) if len(E) else np.zeros(n, int)
    print(f"dual graph: max degree {deg.max() if n else 0}, isolated cells {(deg == 0).sum()}")
    if out.endswith(".bin"):
        with open(out, "wb") as f:
            f.write(struct.pack("<QQ", n, len(E)))
            f.write(E[:, 0].astype("<u4").tobytes())
            f.write(E[:, 1].astype("<u4").tobytes())
    else:
        np.savetxt(out, E, fmt="%d")
    print("wrote", out, f"({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
