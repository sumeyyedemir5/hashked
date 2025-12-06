import binvox_rw
import numpy as np
from skimage import measure
import trimesh

# Dosya yolunu düzenle
with open("C:/Users/sumey/Desktop/hashkovnert/hashkovnert/processed/output2.vox", "rb") as f:
    model = binvox_rw.read_as_3d_array(f)

voxels = model.data.astype(np.uint8)
print("Voxel değer aralığı:", voxels.min(), "-", voxels.max())

verts, faces, normals, _ = measure.marching_cubes(voxels, level=0.5)

mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
mesh.export("output.obj")
