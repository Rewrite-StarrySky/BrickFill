"""E3 (Blender stand-in for a game engine): import `*.parts.glb` headless and run scripted designer operations.

Usage (bpy env): python -I e3_blender_import.py <out_json> <glb> [<glb> ...]
Per asset: import time, hierarchy (parts, socket empties, materials), every part mesh closed and manifold, real size in metres, socket
drop test (a ray cast down onto the mesh from above every socket: distance between the socket and the surface it should sit on),
and scripted edits -- move, scale, delete, re-material, replace the mesh of a part, put a prop on a socket, export and re-import.
Every operation records success, an error text if it failed, and its time. Blender is a DCC tool, not a game engine: this is a
headless import/edit check of the glTF structure, not an engine-native test.
"""
import json
import os
import sys
import tempfile
import time

import bpy  # must come first: it registers the bundled bmesh / mathutils modules
import bmesh
from mathutils import Vector


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.ops.preferences.addon_enable(module='io_scene_gltf2')
    except Exception:
        pass


def world_bbox(obj):
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    lo = Vector((min(c[i] for c in corners) for i in range(3)))
    hi = Vector((max(c[i] for c in corners) for i in range(3)))
    return lo, hi


def timed(record: dict, name: str, fn):
    t0 = time.perf_counter()
    try:
        detail = fn()
        record[name] = {'ok': True, 'ms': 1000 * (time.perf_counter() - t0), **(detail if isinstance(detail, dict) else {})}
    except Exception as exc:  # recorded, not hidden
        record[name] = {'ok': False, 'ms': 1000 * (time.perf_counter() - t0), 'error': f'{type(exc).__name__}: {exc}'}


def mesh_closed(obj) -> tuple[bool, int, float]:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bad = sum(1 for e in bm.edges if not e.is_manifold)
    volume = bm.calc_volume(signed=True)
    bm.free()
    return bad == 0, bad, float(volume)


def test_asset(path: str) -> dict:
    reset()
    record: dict = {'file': os.path.basename(path), 'size_bytes': os.path.getsize(path)}
    timed(record, 'import', lambda: bpy.ops.import_scene.gltf(filepath=path))
    if not record['import']['ok']:
        return record
    objs = list(bpy.context.scene.objects)
    parts = [o for o in objs if o.type == 'MESH']
    sockets = [o for o in objs if o.type == 'EMPTY' and o.name.startswith('socket_')]
    record['hierarchy'] = {'objects': len(objs), 'parts': len(parts), 'sockets': len(sockets),
                           'materials': len({m.name for o in parts for m in o.data.materials if m}),
                           'triangles': int(sum(len(o.data.polygons) for o in parts))}
    closed = [mesh_closed(o) for o in parts]
    record['closed_manifold_parts'] = {'closed': sum(c[0] for c in closed), 'of': len(parts), 'non_manifold_edges': sum(c[1] for c in closed),
                                       'all_volumes_positive': all(c[2] > 0 for c in closed)}
    lo = Vector((min(world_bbox(o)[0][i] for o in parts) for i in range(3)))
    hi = Vector((max(world_bbox(o)[1][i] for o in parts) for i in range(3)))
    record['size_m'] = [round(hi[i] - lo[i], 4) for i in range(3)]  # Blender axes: x, y, z-up

    depsgraph = bpy.context.evaluated_depsgraph_get()
    meta_path = path.replace('.parts.glb', '.meta.json')
    headroom = {m['name']: m.get('headroom') for m in json.load(open(meta_path)).get('sockets', [])} if os.path.exists(meta_path) else {}
    voxel_m = 0.06  # one brick layer: 0.05 m stud pitch x 1.2
    drops, ceilings = [], []
    for s in sockets:
        p = s.matrix_world.translation
        # drop test: from just above the part's own skin (it may bulge ~0.4 layer past the face plane) straight down; the first
        # surface hit is what a prop would rest on
        hit, location, _, _, _, _ = bpy.context.scene.ray_cast(depsgraph, p + Vector((0, 0, 0.03)), Vector((0, 0, -1)))
        drops.append(abs(location.z - p.z) if hit else float('nan'))
        # headroom: upward from the socket to the next surface, against the free layers recorded in meta.json
        # start above the part's own skin, which may bulge up to ~0.4 layer past the face plane
        up, loc_up, _, _, _, _ = bpy.context.scene.ray_cast(depsgraph, p + Vector((0, 0, 0.035)), Vector((0, 0, 1)))
        free_layers = headroom.get(s.name)
        measured = (loc_up.z - p.z) / voxel_m if up else None
        ceilings.append({'name': s.name, 'meta_layers': free_layers, 'measured_layers': measured})
    finite = [e for e in drops if e == e]
    record['socket_drop'] = {'n': len(sockets), 'hit': len(finite), 'max_m': max(finite) if finite else None,
                             'mean_m': sum(finite) / len(finite) if finite else None}
    both = [c for c in ceilings if c['meta_layers'] is not None and c['measured_layers'] is not None]
    record['socket_headroom'] = {'n': len(ceilings), 'compared': len(both),
                                 'max_abs_layer_diff': max((abs(c['measured_layers'] - c['meta_layers']) for c in both), default=None),
                                 'mismatch_over_1_layer': sum(1 for c in both if abs(c['measured_layers'] - c['meta_layers']) > 1.0),
                                 # meta.json headroom is a conservative lower bound of the free height: a violation means the skin
                                 # intrudes into space the metadata calls free (more than one layer of slack)
                                 'lower_bound_violations': sum(1 for c in both if c['meta_layers'] > c['measured_layers'] + 1.0),
                                 'open_sky': sum(1 for c in ceilings if c['measured_layers'] is None)}

    part = max(parts, key=lambda o: len(o.data.polygons))
    other = [o for o in parts if o is not part]
    before = {o.name: [tuple(v.co) for v in o.data.vertices[:20]] for o in other}

    def move():
        b0 = world_bbox(part)[0].copy()
        part.location.x += 0.1
        bpy.context.view_layer.update()
        assert abs((world_bbox(part)[0].x - b0.x) - 0.1) < 1e-6

    def scale():
        w0 = world_bbox(part)
        part.scale.x *= 1.2
        bpy.context.view_layer.update()
        w1 = world_bbox(part)
        assert abs((w1[1].x - w1[0].x) / (w0[1].x - w0[0].x) - 1.2) < 1e-4

    def retexture():
        mat = bpy.data.materials.new('designer_wood')
        mat.diffuse_color = (0.4, 0.25, 0.1, 1.0)
        part.data.materials.clear()
        part.data.materials.append(mat)
        assert part.data.materials[0].name == 'designer_wood'

    def replace_mesh():
        new = bpy.data.meshes.new('replacement')
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=0.1)
        bm.to_mesh(new)
        bm.free()
        old = part.data
        part.data = new
        assert part.data is new and old is not new

    def prop():
        if not sockets:
            raise RuntimeError('asset has no sockets')
        s = sockets[0]
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.05)
        mesh = bpy.data.meshes.new('pillow')
        bm.to_mesh(mesh)
        bm.free()
        pillow = bpy.data.objects.new('pillow', mesh)
        bpy.context.scene.collection.objects.link(pillow)
        pillow.parent = s
        pillow.location = (0, 0, 0.05)  # resting on the socket
        bpy.context.view_layer.update()
        gap = world_bbox(pillow)[0].z - s.matrix_world.translation.z
        assert abs(gap) < 1e-6
        return {'prop_to_socket_gap_m': gap}

    def delete_other():
        victim = other[0]
        bpy.data.objects.remove(victim, do_unlink=True)
        assert all(tuple(v.co) == c for o in other[1:] for v, c in zip(o.data.vertices[:20], before[o.name]))

    timed(record, 'move_part', move)
    timed(record, 'scale_part', scale)
    timed(record, 'change_material', retexture)
    timed(record, 'place_prop_on_socket', prop)
    if other:
        timed(record, 'delete_part_others_unchanged', delete_other)
    timed(record, 'replace_part_mesh', replace_mesh)

    def roundtrip():
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'edited.glb')
            bpy.ops.export_scene.gltf(filepath=out, export_format='GLB')
            n0 = len([o for o in bpy.context.scene.objects if o.type == 'MESH'])
            reset()
            bpy.ops.import_scene.gltf(filepath=out)
            n1 = len([o for o in bpy.context.scene.objects if o.type == 'MESH'])
            assert n1 >= 1
            return {'meshes_before_export': n0, 'meshes_after_reimport': n1}

    timed(record, 'export_and_reimport', roundtrip)
    return record


def main():
    out_json, files = sys.argv[1], sys.argv[2:]
    results = [test_asset(f) for f in files]
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=1)
    ops = ['import', 'move_part', 'scale_part', 'change_material', 'place_prop_on_socket', 'delete_part_others_unchanged',
           'replace_part_mesh', 'export_and_reimport']
    print(f'{len(results)} assets')
    for op in ops:
        rows = [r[op] for r in results if op in r]
        if rows:
            ms = sorted(r['ms'] for r in rows)
            print(f'  {op:30s} ok {sum(r["ok"] for r in rows)}/{len(rows)}  median {ms[len(ms) // 2]:.1f} ms')
    for r in results:
        h, c, d = r.get('hierarchy', {}), r.get('closed_manifold_parts', {}), r.get('socket_drop', {})
        print(f'  {r["file"]}: parts {h.get("parts")} sockets {h.get("sockets")} closed {c.get("closed")}/{c.get("of")} '
              f'size {r.get("size_m")} socket drop max {d.get("max_m")}')


if __name__ == '__main__':
    main()
