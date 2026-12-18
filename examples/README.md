# CartoAgent Runnable Examples & Sample Datasets

All examples run out-of-the-box using bundled sample datasets under `examples/samples/` and write outputs to `examples/output/`.

## Quick Run

```bash
# 1. Render all Deep Learning Architecture & Python GIS examples (no QGIS required for 01-06)
python examples/01_palette_system.py
python examples/02_dl_unet_mamba_j1.py
python examples/03_dl_multimodal_vlm_j2.py
python examples/04_dl_pointcloud_voxel_j4.py
python examples/05_dl_physics_moe_j6.py
python examples/06_gis_choropleth_map.py

# 2. Declarative JSON Deep Learning Architecture rendering + strict audit (J3 & J5)
python -m cartoagent.cli dl-render examples/samples/dl_specs/bimamba_cd_j3.json examples/samples/dl_specs/chronomem_j5.json --out examples/output --strict

# 3. End-to-end Headless PyQGIS Relief Atlas Plate (requires local QGIS 3.x)
python examples/07_gis_qgis_relief_plate.py

# 4. Run strict publication image audit across generated plates
python -m cartoagent.cli audit examples/output/*.png --strict
```
