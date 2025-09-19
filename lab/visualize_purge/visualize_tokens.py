
import argparse, math
import numpy as np
import torch
import open3d as o3d
from pytorch3d.ops import sample_farthest_points

# ---------- mini HSV→RGB palette (no Matplotlib) ----------------------------
def distinct_rgb(i: int, k: int):
    h = (i / k) % 1.0
    s, v = 0.75, 0.95
    c = v * s
    x = c * (1 - abs((h * 6) % 2 - 1))
    m = v - c
    r_, g_, b_ = [(c, x, 0), (x, c, 0), (0, c, x),
                  (0, x, c), (x, 0, c), (c, 0, x)][int(h * 6)]
    return r_ + m, g_ + m, b_ + m

# ---------- your camera helper, adapted for Filament ------------------------
def set_camera(cam, azimuth, elevation, distance=1.5):
    """Place the camera on a sphere of given radius, looking at the origin."""
    azimuth   = np.radians(azimuth)
    elevation = np.radians(elevation)

    cam_x = distance * np.cos(elevation) * np.cos(azimuth)
    cam_y = distance * np.cos(elevation) * np.sin(azimuth)
    cam_z = distance * np.sin(elevation)

    eye    = [cam_x, cam_y, cam_z]
    centre = [0, 0, 0]
    up     = [0, 1, 0]

    # Filament API: look_at(center, eye, up)
    cam.look_at(centre, eye, up)

# ---------- main pipeline ----------------------------------------------------
def render_patchification(ply_path: str,
                          n_centres: int,
                          radius: float,
                          radius_s: float,
                          png_out: str,
                          use_gpu: bool = False,
                          alpha: float = 0.35,
                          img_w: int = 1920,
                          img_h: int = 1080):
    # 1. load cloud ---------------------------------------------------------
    pcd = o3d.io.read_point_cloud(ply_path)
    pts = np.asarray(pcd.points, dtype=np.float32)

    # 2. FPS centres --------------------------------------------------------
    xyz = torch.from_numpy(pts).unsqueeze(0)
    if use_gpu and torch.cuda.is_available():
        xyz = xyz.cuda()
    _, idx = sample_farthest_points(xyz, K=n_centres)
    centres = pts[idx[0].cpu().numpy()]

    # 3. off-screen renderer -----------------------------------------------
    renderer = o3d.visualization.rendering.OffscreenRenderer(img_w, img_h)
    scene    = renderer.scene
    scene.set_background([1.0, 1.0, 1.0, 0.0])          # transparent

    # 3a. small grey spheres for every point
    tiny_ref = o3d.geometry.TriangleMesh.create_sphere(radius_s)
    tiny_ref.compute_vertex_normals()
    tiny_ref.paint_uniform_color([0.6, 0.6, 0.6])

    for j, p in enumerate(pts):
        m = o3d.geometry.TriangleMesh(tiny_ref)
        m.translate(p)
        mat                 = o3d.visualization.rendering.MaterialRecord()
        mat.shader          = "defaultLit"
        scene.add_geometry(f"pt_{j}", m, mat)

    # 3b. large translucent patch spheres
    for i, c in enumerate(centres):
        r, g, b = distinct_rgb(i, n_centres)
        big = o3d.geometry.TriangleMesh.create_sphere(radius)
        big.compute_vertex_normals()
        big.translate(c)

        mat                 = o3d.visualization.rendering.MaterialRecord()
        mat.shader          = "defaultLitTransparency"
        mat.base_color      = [r, g, b, alpha]
        scene.add_geometry(f"patch_{i}", big, mat)

    # 4. camera -------------------------------------------------------------
    extent   = np.linalg.norm(pts.max(0) - pts.min(0))
    cam_dist = 1.5 * extent if extent > 0 else 1.5
    set_camera(scene.camera, azimuth=30, elevation=30, distance=cam_dist)

    # 5. render & save ------------------------------------------------------
    img = renderer.render_to_image()
    o3d.io.write_image(png_out, img, 9)
    print(f"✓ Transparent PNG saved → {png_out}")

# ---------- CLI --------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ply",
        default="/home/moslem/projects/tt_pruning/lab/visualize_purge/corrupted_plane_background/pointcloud_3.ply",
        help="Input .ply file",
    )
    ap.add_argument("--n_centres", type=int, default=16)
    ap.add_argument(
        "--radius", type=float, default=0.3, help="Patch radius (same units as cloud)"
    )
    ap.add_argument("--radius_s", type=float, default=0.01, help="Small sphere radius (same units as cloud)")
    ap.add_argument("--png", default="patch_view.png")
    args = ap.parse_args()
    render_patchification(
        args.ply,
        args.n_centres,
        args.radius,
        args.radius_s,
        args.png,
        use_gpu=torch.cuda.is_available(),
    )
