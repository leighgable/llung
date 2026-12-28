"""llung_cad — helpers for llung's `cad` tool.

Every `cad` session starts with::

    from build123d import *
    from llung_cad import *

Two ways to make geometry:

* **Parametric (B-rep, preferred)** — build123d: ``BuildPart``, ``Box``,
  ``Cylinder``, ``Hole``, ``fillet``, ``offset`` ... Exact geometry,
  exports STL *and* STEP, and the script is the source of truth: to
  change a part, edit and re-run the script.
* **Mesh (existing STL files)** — an STL is only triangles; OpenCascade
  booleans on thousands of triangle faces are slow and fragile. Load it
  with :func:`mesh_load`, then :func:`mesh_cut` / :func:`mesh_union` /
  :func:`mesh_intersect` (manifold3d). Cutters can be build123d solids.
  For 3D printing / CNC of a finished mesh, :func:`stl_to_step`
  reverse-engineers a B-rep (sew triangles, unify coplanar faces) and
  writes a STEP file.

Always finish with :func:`save`: it writes STL (+ STEP for B-rep) and a
4-view PNG preview under ``$LLUNG_RUNS_DIR/cad/`` and prints the size,
volume and watertightness. Units are millimetres.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

__all__ = [
    "OUT",
    "cad_help",
    "save",
    "stats",
    "render",
    "to_mesh",
    "to_manifold",
    "from_manifold",
    "mesh_load",
    "stl_to_step",
    "mesh_check",
    "mesh_repair",
    "mesh_cut",
    "mesh_union",
    "mesh_intersect",
]

#: Default tessellation for B-rep -> mesh (mm / radians). Fine enough for
#: 3D printing; raise for huge parts.
TOLERANCE = 0.01
ANGULAR_TOLERANCE = 0.1
#: Above this many triangles the preview is drawn from a simplified copy.
PREVIEW_MAX_TRIANGLES = 60_000
#: Previews stay under this so the agent harness can attach them to the
#: model's prompt (image attachments are capped at 512 KiB).
PREVIEW_MAX_BYTES = 480_000
#: Printed after a preview is written; the llung harness attaches the
#: newest such image to the tool result for multimodal models.
IMAGE_MARK = "[llung:image {}]"


def _out_dir() -> Path:
    runs = os.environ.get("LLUNG_RUNS_DIR")
    base = Path(runs) if runs else Path.cwd()
    return base / "cad"


#: Where :func:`save` writes (``$LLUNG_RUNS_DIR/cad``).
OUT = _out_dir()


def _name_hint(exc: NameError) -> str:
    """For the cad session runner: what to say when the code used a name
    that doesn't exist (models guess helpers like `cad_render`)."""
    import difflib
    import sys

    name = getattr(exc, "name", None) or ""
    known = sorted(set(__all__) | {n for n in vars(sys.modules["__main__"]) if not n.startswith("_")})
    close = difflib.get_close_matches(name, known, n=3, cutoff=0.5)
    hint = f"hint: '{name}' does not exist."
    if close:
        hint += f" Did you mean: {', '.join(close)}?"
    return (
        hint + " llung_cad provides: " + ", ".join(n for n in __all__ if n != "OUT")
        + " (render(obj, 'name') draws a preview you can see; cad_help() prints the reference)."
    )


def cad_help() -> None:
    """Print the quick reference."""
    print(__doc__)
    print(
        "Functions:\n"
        "  save(obj, 'name')          STL (+STEP) + name.png preview + stats; returns a dict\n"
        "  stats(obj)                 size/volume/triangles/watertight as a dict (no files)\n"
        "  render(obj, 'name', views=('iso','front','right','top'))  preview PNG (you see it)\n"
        "  mesh_load('box.stl')       existing STL -> trimesh (prints its stats)\n"
        "  mesh_check(mesh)           is it a closed manifold (needed for booleans)?\n"
        "  mesh_repair(mesh)          merge/fix normals/fill holes, then check again\n"
        "  mesh_cut(mesh, *cutters)   subtract solids (build123d shapes or meshes)\n"
        "  mesh_union / mesh_intersect\n"
        "  to_mesh(obj) / to_manifold(obj) / from_manifold(m)\n"
        f"Output dir: {OUT}"
    )


# ── conversions ──────────────────────────────────────────────────────────


def _unwrap(obj: Any) -> Any:
    """A build123d builder (BuildPart ...) -> its object."""
    for attr in ("part", "sketch", "line"):
        if type(obj).__name__.startswith("Build") and hasattr(obj, attr):
            inner = getattr(obj, attr)
            if inner is not None:
                return inner
    if isinstance(obj, (list, tuple)):
        import build123d as bd

        return bd.Compound(children=[_unwrap(o) for o in obj])
    return obj


def _is_brep(obj: Any) -> bool:
    import build123d as bd

    return isinstance(obj, bd.Shape)


def _is_manifold(obj: Any) -> bool:
    import manifold3d

    return isinstance(obj, manifold3d.Manifold)


def to_mesh(obj: Any, tolerance: float = TOLERANCE, angular_tolerance: float = ANGULAR_TOLERANCE):
    """Anything (build123d shape/builder, trimesh, Manifold) -> trimesh.Trimesh."""
    import trimesh

    obj = _unwrap(obj)
    if isinstance(obj, trimesh.Trimesh):
        return obj
    if _is_manifold(obj):
        return from_manifold(obj)
    if _is_brep(obj):
        if not obj.solids() and not obj.faces():
            raise ValueError("this shape has no faces (a 2D sketch or wire?) — extrude it first")
        verts, tris = obj.tessellate(tolerance, angular_tolerance)
        v = np.array([[p.X, p.Y, p.Z] for p in verts], dtype=np.float64)
        f = np.array(tris, dtype=np.int64).reshape(-1, 3)
        return _clean(trimesh.Trimesh(vertices=v, faces=f, process=True))
    if isinstance(obj, trimesh.Scene):
        return obj.to_geometry()
    raise TypeError(f"don't know how to mesh a {type(obj).__name__}")


def _clean(mesh):
    """Merge coincident vertices and drop zero-area triangles (OpenCascade
    emits a few at sphere poles; they make a closed solid look leaky)."""
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def to_manifold(obj: Any):
    """-> manifold3d.Manifold (raises with the reason if the mesh isn't closed)."""
    import manifold3d

    obj = _unwrap(obj)
    if _is_manifold(obj):
        return obj
    mesh = to_mesh(obj)
    m = manifold3d.Manifold(
        manifold3d.Mesh64(
            vert_properties=np.ascontiguousarray(mesh.vertices, dtype=np.float64),
            tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint32),
        )
    )
    status = m.status()
    if status != manifold3d.Error.NoError:
        raise ValueError(
            f"not a closed manifold mesh ({status.name}): booleans need a watertight solid — "
            "try mesh_repair(mesh) first, or rebuild the part parametrically"
        )
    return m


def from_manifold(m) -> Any:
    import trimesh

    mesh = m.to_mesh64()
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vert_properties)[:, :3],
        faces=np.asarray(mesh.tri_verts),
        process=True,
    )


# ── inspection ───────────────────────────────────────────────────────────


def _r(x: float, nd: int = 3) -> float:
    return float(round(float(x), nd))


def stats(obj: Any) -> dict:
    """Size, volume, triangles and watertightness of anything savable."""
    obj = _unwrap(obj)
    mesh = to_mesh(obj)
    lo, hi = mesh.bounds
    out: dict[str, Any] = {
        "kind": "brep" if _is_brep(obj) else "mesh",
        "size_mm": [_r(v) for v in (hi - lo)],
        "min_mm": [_r(v) for v in lo],
        "max_mm": [_r(v) for v in hi],
        "triangles": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
    }
    if _is_brep(obj):
        out["volume_mm3"] = _r(obj.volume, 2)
        out["solids"] = len(obj.solids())
        out["faces"] = len(obj.faces())
        out["valid"] = bool(obj.is_valid)
    else:
        out["volume_mm3"] = _r(mesh.volume, 2) if mesh.is_watertight else None
        out["bodies"] = int(len(mesh.split(only_watertight=False)))
    return out


def _summary(st: dict) -> str:
    sx, sy, sz = st["size_mm"]
    parts = [f"size {sx:g} × {sy:g} × {sz:g} mm (min {tuple(st['min_mm'])}, max {tuple(st['max_mm'])})"]
    if st.get("volume_mm3") is not None:
        parts.append(f"volume {st['volume_mm3']:g} mm³")
    parts.append(f"{st['triangles']} triangles")
    parts.append("watertight" if st["watertight"] else "NOT watertight")
    if "solids" in st:
        parts.append(f"{st['solids']} solid(s), {st['faces']} faces" + ("" if st["valid"] else ", INVALID B-rep"))
    elif "bodies" in st:
        parts.append(f"{st['bodies']} body(ies)")
    return " · ".join(parts)


def stl_to_step(
    stl: str | os.PathLike,
    step: str | os.PathLike | None = None,
    *,
    linear_tol: float = 1e-4,
    angular_tol: float = 1e-2,  # ~0.57°; merges nearly coplanar triangles
) -> Path:
    """Convert an STL mesh to a STEP B-rep; returns the .step path.

    Reverse-engineers solid geometry from the triangulation: sew the
    triangles into a shell, unify coplanar faces and collinear edges
    (so a cube becomes 6 faces, not thousands of triangles), promote
    the shell to a solid when watertight, then write STEP via
    OpenCascade. For 3D printing / CNC of a mesh you only have as STL.

    ``step`` defaults to ``OUT/<stl-stem>.step`` (``$LLUNG_RUNS_DIR/cad``).
    ``angular_tol`` trades face count against fidelity: larger merges
    more nearly-coplanar triangles (``ConcatBSplines`` stays off — much
    faster on flat triangle soups)."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_MakeWire,
        BRepBuilderAPI_Sewing,
    )
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.RWStl import RWStl
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopoDS import TopoDS

    src = Path(stl).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"{src} not found (relative paths resolve against {Path.cwd()})")
    dst = Path(step).expanduser() if step is not None else _target(src.stem).with_suffix(".step")
    dst.parent.mkdir(parents=True, exist_ok=True)

    triangulation = RWStl.ReadFile_s(str(src))
    if triangulation is None:
        raise ValueError(f"could not read STL file: {src}")

    sewing = BRepBuilderAPI_Sewing(linear_tol)
    for i in range(1, triangulation.NbTriangles() + 1):
        tri = triangulation.Triangle(i)
        n1, n2, n3 = tri.Get()
        e1 = BRepBuilderAPI_MakeEdge(triangulation.Node(n1), triangulation.Node(n2)).Edge()
        e2 = BRepBuilderAPI_MakeEdge(triangulation.Node(n2), triangulation.Node(n3)).Edge()
        e3 = BRepBuilderAPI_MakeEdge(triangulation.Node(n3), triangulation.Node(n1)).Edge()
        wire = BRepBuilderAPI_MakeWire(e1, e2, e3).Wire()
        sewing.Add(BRepBuilderAPI_MakeFace(wire, True).Face())
    sewing.Perform()
    shape = sewing.SewedShape()

    unifier = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    unifier.SetLinearTolerance(linear_tol)
    unifier.SetAngularTolerance(angular_tol)
    unifier.SetSafeInputMode(False)  # no defensive copy; input is throwaway
    unifier.AllowInternalEdges(False)  # strip internal triangle edges
    unifier.Build()
    shape = unifier.Shape()

    if shape.ShapeType() == TopAbs_SHELL:
        solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(shape))
        if solid.IsDone():
            shape = solid.Solid()

    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    if writer.Write(str(dst)) != IFSelect_RetDone:
        raise RuntimeError(f"failed to write STEP file to {dst}")

    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL as _SHELL
    from OCP.TopExp import TopExp_Explorer

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    n_faces = 0
    while exp.More():
        n_faces += 1
        exp.Next()
    kind = "shell (not watertight)" if shape.ShapeType() == _SHELL else "solid"
    print(f"converted {src.resolve()} -> {dst} ({kind}, {n_faces} faces)")
    return dst


def mesh_check(obj: Any, quiet: bool = False) -> dict:
    """Is this mesh a closed manifold (what booleans and slicers need)?"""
    import manifold3d

    mesh = to_mesh(obj)
    st = stats(mesh)
    m = manifold3d.Manifold(
        manifold3d.Mesh64(
            vert_properties=np.ascontiguousarray(mesh.vertices, dtype=np.float64),
            tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint32),
        )
    )
    st["manifold"] = m.status().name
    st["winding_consistent"] = bool(mesh.is_winding_consistent)
    st["boolean_ready"] = st["manifold"] == "NoError"
    if not quiet:
        print(_summary(st) + f" · manifold: {st['manifold']}" + ("" if st["boolean_ready"] else " — try mesh_repair()"))
    return st


def mesh_repair(obj: Any):
    """Best-effort repair: merge vertices, drop degenerate/duplicate faces,
    fix normals, fill small holes. Returns a new mesh; check it again."""
    import trimesh

    mesh = to_mesh(obj).copy()
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fill_holes(mesh)
    mesh_check(mesh)
    return mesh


def mesh_load(path: str | os.PathLike, quiet: bool = False):
    """Load an STL/OBJ/PLY/3MF/GLB as one trimesh.Trimesh (prints its stats).

    Relative paths resolve against the workspace (the session's cwd)."""
    import trimesh

    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"{p} not found (relative paths resolve against {Path.cwd()})")
    mesh = _clean(trimesh.load(p, force="mesh"))
    if not quiet:
        st = mesh_check(mesh, quiet=True)
        print(f"loaded {p.resolve()}: " + _summary(st) + f" · manifold: {st['manifold']}")
    return mesh


# ── mesh booleans ────────────────────────────────────────────────────────


def _boolean(base: Any, others: Iterable[Any], op: str):
    result = to_manifold(base)
    for o in others:
        other = to_manifold(o)
        if op == "cut":
            result = result - other
        elif op == "union":
            result = result + other
        else:
            result = result ^ other
    if result.is_empty():
        print(f"warning: mesh_{op} produced an EMPTY result — check the cutter positions (stats(obj)['min_mm'/'max_mm'])")
    return from_manifold(result)


def mesh_cut(mesh: Any, *cutters: Any):
    """Subtract cutters (build123d solids or meshes) from a mesh.

    E.g. a 12 mm hole through the side wall of a box loaded from STL::

        box = mesh_load("box.stl")
        hole = Pos(0, -25, 15) * Rot(90, 0, 0) * Cylinder(6, 10)
        save(mesh_cut(box, hole), "box_with_hole")
    """
    return _boolean(mesh, cutters, "cut")


def mesh_union(mesh: Any, *others: Any):
    return _boolean(mesh, others, "union")


def mesh_intersect(mesh: Any, *others: Any):
    return _boolean(mesh, others, "intersect")


# ── output ───────────────────────────────────────────────────────────────

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)*$")


def _target(name: str) -> Path:
    name = re.sub(r"\.(stl|step|stp|png)$", "", name.strip(), flags=re.I)
    if not _NAME.match(name) or ".." in name:
        raise ValueError(f"bad name {name!r}: use letters, digits, . _ - (and / for subfolders)")
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# View name -> (direction TOWARD the viewer, screen-up hint).
_VIEWS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "iso": ((1.0, -1.0, 0.8), (0.0, 0.0, 1.0)),
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "back": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "bottom": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
}
# Which world axes the orthographic views show (for mm-labelled axes).
_AXES = {
    "front": ("X", "Z"),
    "back": ("-X", "Z"),
    "right": ("Y", "Z"),
    "left": ("-Y", "Z"),
    "top": ("X", "Y"),
    "bottom": ("X", "-Y"),
}


def _camera(view: str) -> np.ndarray:
    """Rows: screen-right, screen-up, toward-viewer (world -> camera)."""
    toward, up = _VIEWS[view]
    v = np.array(toward, dtype=np.float64)
    v /= np.linalg.norm(v)
    x = np.cross(np.array(up, dtype=np.float64), v)
    x /= np.linalg.norm(x)
    y = np.cross(v, x)
    return np.stack([x, y, v])


def _rasterize(vertices: np.ndarray, faces: np.ndarray, cam: np.ndarray, size: int):
    """Orthographic z-buffer: per-pixel nearest face id (-1 = background).

    Returns (face_id, depth, (umin, vmin, scale)) — pixel (r, c) maps to
    camera u = umin + (c + .5) / scale, v = vmin + (size - r - .5) / scale."""
    p = vertices @ cam.T  # (u, v, depth); larger depth = closer
    lo = p[:, :2].min(axis=0)
    hi = p[:, :2].max(axis=0)
    span = float(max(hi[0] - lo[0], hi[1] - lo[1], 1e-9))
    margin = 0.04 * span
    scale = (size - 1) / (span + 2 * margin)
    umin = (lo[0] + hi[0]) / 2 - (size / scale) / 2
    vmin = (lo[1] + hi[1]) / 2 - (size / scale) / 2
    px = (p[:, 0] - umin) * scale - 0.5  # column coordinate of pixel centers
    py = (size - 0.5) - (p[:, 1] - vmin) * scale  # row coordinate
    depth = np.full((size, size), -np.inf)
    face_id = np.full((size, size), -1, dtype=np.int64)
    tri_x = px[faces]
    tri_y = py[faces]
    tri_z = p[:, 2][faces]
    x0 = np.clip(np.floor(tri_x.min(axis=1)).astype(int), 0, size - 1)
    x1 = np.clip(np.ceil(tri_x.max(axis=1)).astype(int), 0, size - 1)
    y0 = np.clip(np.floor(tri_y.min(axis=1)).astype(int), 0, size - 1)
    y1 = np.clip(np.ceil(tri_y.max(axis=1)).astype(int), 0, size - 1)
    for i in range(len(faces)):
        if x1[i] < x0[i] or y1[i] < y0[i]:
            continue
        (ax, bx, cx), (ay, by, cy), (az, bz, cz) = tri_x[i], tri_y[i], tri_z[i]
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-12:
            continue
        ys, xs = np.mgrid[y0[i] : y1[i] + 1, x0[i] : x1[i] + 1]
        w0 = ((bx - xs) * (cy - ys) - (by - ys) * (cx - xs)) / area
        w1 = ((cx - xs) * (ay - ys) - (cy - ys) * (ax - xs)) / area
        w2 = 1.0 - w0 - w1
        eps = -1e-6
        inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not inside.any():
            continue
        z = w0 * az + w1 * bz + w2 * cz
        rows, cols = ys[inside], xs[inside]
        zin = z[inside]
        closer = zin > depth[rows, cols]
        depth[rows[closer], cols[closer]] = zin[closer]
        face_id[rows[closer], cols[closer]] = i
    return face_id, depth, (umin, vmin, scale)


def _shade(mesh, face_id: np.ndarray, depth: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """RGB image: lambert-shaded faces, dark feature edges and silhouettes."""
    size = face_id.shape[0]
    img = np.ones((size, size, 3))
    hit = face_id >= 0
    normals = mesh.face_normals @ cam.T  # camera space
    n = normals[np.clip(face_id, 0, None)]
    light = np.array([-0.35, 0.5, 0.8])
    light /= np.linalg.norm(light)
    front = n[..., 2] >= 0
    lam = np.clip(np.abs(n @ light), 0, 1)
    base = np.where(front[..., None], np.array([0.40, 0.60, 0.88]), np.array([0.85, 0.55, 0.35]))
    col = (0.30 + 0.70 * lam)[..., None] * base
    # Depth cue: farther surfaces darker, so an opening (seeing the far
    # wall through it) reads as a hole even in a straight-on view.
    if hit.any():
        dmin, dmax = depth[hit].min(), depth[hit].max()
        near = (depth - dmin) / max(dmax - dmin, 1e-9)
        col = col * (0.55 + 0.45 * np.clip(np.nan_to_num(near), 0, 1))[..., None]
    img[hit] = col[hit]
    # Edges: neighbours on a different face whose normal differs (crease)
    # or whose depth jumps (silhouette/occlusion), plus the outline.
    edge = np.zeros_like(hit)
    span = float(np.nanmax(np.where(hit, depth, np.nan)) - np.nanmin(np.where(hit, depth, np.nan))) if hit.any() else 1.0
    for dr, dc in ((0, 1), (1, 0)):
        a = face_id[: size - dr, : size - dc]
        b = face_id[dr:, dc:]
        ha, hb = a >= 0, b >= 0
        diff = ha != hb
        both = ha & hb & (a != b)
        na = normals[np.clip(a, 0, None)]
        nb = normals[np.clip(b, 0, None)]
        crease = both & ((na * nb).sum(axis=-1) < 0.94)
        with np.errstate(invalid="ignore"):
            dz = np.abs(depth[: size - dr, : size - dc] - depth[dr:, dc:])
        jump = both & (np.nan_to_num(dz, posinf=0) > 0.02 * max(span, 1e-9))
        e = diff | crease | jump
        # Both sides: 2 px lines survive the figure's downscaling.
        edge[: size - dr, : size - dc] |= e
        edge[dr:, dc:] |= e
    img[edge] = np.array([0.12, 0.14, 0.18])
    return img


def render(
    obj: Any,
    name: str | None = None,
    views: Iterable[str] = ("iso", "front", "right", "top"),
    title: str | None = None,
    size: int = 520,
) -> Path:
    """Shaded multi-view PNG (orthographic, hidden surfaces removed, edges
    drawn; front/right/top axes in mm). Faces seen from behind (inside of
    an open shell) are orange. Returns the PNG path; in a llung cad session
    the image is attached to the tool result so you can look at it.

    views: any of iso, front, back, right, left, top, bottom."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mesh = to_mesh(obj)
    if len(mesh.faces) > PREVIEW_MAX_TRIANGLES:
        try:
            diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
            mesh = from_manifold(to_manifold(mesh).simplify(diag * 0.002))
        except Exception:
            pass  # draw the full mesh; slower but still correct
    views = [v for v in views if v in _VIEWS] or ["iso"]
    cols = 2 if len(views) > 1 else 1
    rows = math.ceil(len(views) / cols)
    fig = plt.figure(figsize=(5.2 * cols, 5.0 * rows), dpi=130)
    for i, view in enumerate(views):
        cam = _camera(view)
        face_id, depth, (umin, vmin, scale) = _rasterize(mesh.vertices, mesh.faces, cam, size)
        img = _shade(mesh, face_id, depth, cam)
        ax = fig.add_subplot(rows, cols, i + 1)
        extent = (umin, umin + size / scale, vmin, vmin + size / scale)
        ax.imshow(img, extent=extent, origin="upper", interpolation="antialiased")
        if view in _AXES:
            h, v = _AXES[view]
            ax.set_xlabel(f"{h} (mm)")
            ax.set_ylabel(f"{v} (mm)")
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_title(view)
    lo, hi = mesh.bounds
    sx, sy, sz = hi - lo
    fig.suptitle(f"{title or name or 'part'} — {sx:.1f} × {sy:.1f} × {sz:.1f} mm")
    fig.tight_layout()
    path = _target(name or "preview").with_suffix(".png")
    # Small enough to attach to a model prompt: step the dpi down.
    for dpi in (130, 105, 85, 70, 55):
        fig.savefig(path, dpi=dpi)
        if path.stat().st_size <= PREVIEW_MAX_BYTES:
            break
    plt.close(fig)
    if not _quiet_render:
        print(IMAGE_MARK.format(path))
    return path


# save() prints the marker itself (after its summary).
_quiet_render = False


def save(
    obj: Any,
    name: str,
    *,
    stl: bool = True,
    step: bool = True,
    preview: bool = True,
    tolerance: float = TOLERANCE,
    angular_tolerance: float = ANGULAR_TOLERANCE,
) -> dict:
    """Write ``OUT/name.stl`` (+ ``.step`` for B-rep shapes) and a
    ``name.png`` preview; print and return size/volume/watertightness.

    ``obj``: a build123d shape or builder (``BuildPart``), a list of
    shapes, a trimesh mesh, or a manifold3d Manifold."""
    obj = _unwrap(obj)
    base = _target(name)
    files: dict[str, str] = {}
    if _is_brep(obj):
        import build123d as bd

        if stl:
            # From the cleaned tessellation (not export_stl): the file
            # is exactly what stats() measured.
            to_mesh(obj, tolerance, angular_tolerance).export(base.with_suffix(".stl"))
            files["stl"] = str(base.with_suffix(".stl"))
        if step:
            bd.export_step(obj, str(base.with_suffix(".step")))
            files["step"] = str(base.with_suffix(".step"))
    elif stl:
        to_mesh(obj).export(base.with_suffix(".stl"))
        files["stl"] = str(base.with_suffix(".stl"))
    st = stats(obj)
    if preview:
        global _quiet_render
        _quiet_render = True
        try:
            files["preview"] = str(render(obj, name))
        finally:
            _quiet_render = False
    st["files"] = files
    base.with_suffix(".json").write_text(json.dumps(st, indent=2))
    exts = ", ".join(Path(f).suffix for f in files.values())
    print(f"saved {name} -> {base}{{{exts}}}")
    print("  " + _summary(st))
    if not st["watertight"]:
        print("  warning: not watertight — slicers may fail; see mesh_check()/mesh_repair()")
    if "preview" in files:
        print(IMAGE_MARK.format(files["preview"]))
    return st
