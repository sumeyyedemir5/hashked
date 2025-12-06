import numpy as np
from skimage import measure
import trimesh

# binvox_rw.py dosyanın proje içinde olması gerekiyor
import binvox_rw

# Binvox dosyasının yolu
input_vox = "C:/Users/sumey/Desktop/hashkovnert/hashkovnert/processed/output2.vox"
output_obj = "C:/Users/sumey/Desktop/hashkovnert/hashkovnert/processed/output2.obj"

# binvox dosyasını oku
with open(input_vox, "rb") as f:
    model = binvox_rw.read_as_3d_array(f)

# Voxel verisini float array'e çevir
voxels = model.data.astype(np.uint8)

# Marching cubes ile mesh oluştur
verts, faces, normals, _ = measure.marching_cubes(voxels, level=0.5)
mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)

# OBJ olarak kaydet
mesh.export(output_obj)
print("✅ .vox → .obj dönüştürme tamamlandı:", output_obj)
