# recon3d

```text
       .  *  .
     .- [ objeto ] -.
   /  3D <- 2D  <-   \
  '-------------------'
        ☐ PLY / NPY
```

Reconstrucción 3D monocular con OpenCV: convierte vídeo o cámara en una nube de puntos del objeto, separándola del fondo y exportándola a PLY o NPY.

**Estado:** MVP clásico con SfM; segmentación y métricas compartidas. El carril aprendido queda preparado para el futuro.

```bash
uv sync
uv run pytest
uv run ruff check .
```

Proyecto de aprendizaje creado por Nicolás Sánchez Álvarez, inspirado y creado para el trabajo de David Sánchez.


