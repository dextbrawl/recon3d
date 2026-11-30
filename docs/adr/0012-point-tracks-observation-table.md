# Pistas de visibilidad como tabla plana de observaciones y registro secuencial

- **Estado**: Aceptada; el punto 3 (emparejar solo con la última vista registrada) queda modificado por ADR-0015
- **Fecha de resolución**: 2026-11-23

Decidimos, para el bucle incremental (Ticket 7B, #9) y su consumo en BA (#10) y SOR (#11):

1. **Representación**: las pistas se guardan como una tabla plana `Observations` con tres arrays paralelos: `camera_idx (M,)`, `point_idx (M,)` y `uv (M, 2)`. Cada fila es un residuo de reproyección: "la cámara `camera_idx` ve el punto `point_idx` en el píxel `uv`". Durante la construcción, el bucle usa un diccionario interno por vista `keypoint -> point_id`, que no sale del módulo.
2. **Contrato**: `ReconstructionResult` gana un campo opcional `observations: Observations | None = None`. Es retrocompatible. `camera_idx` indexa `poses` y `point_idx` indexa `points`. Cualquier operación que elimine puntos (SOR) debe reindexar las observaciones (`Observations.select_points`).
3. **Emparejamiento**: cada vista nueva se empareja solo con la **última vista registrada**. Las pistas largas surgen por encadenamiento: si el keypoint `a` de la vista `k-1` ya pertenece al punto `p`, su pareja `b` en la vista `k` añade una observación a `p`.
4. **Seam de entrada**: el bucle recibe una lista de `ViewFeatures(keypoints (N, 2), descriptors (N, D), colors (N, 3) | None)`. En vídeo real salen de `extract_features`. En los tests sintéticos cada punto 3D tiene un descriptor aleatorio (más ruido por vista), así que el `match_features` real queda probado.

## Motivo

- La tabla plana es exactamente la forma que necesita el BA: cada fila genera 2 residuos que dependen de una cámara y un punto, y de ahí sale `jac_sparsity` directamente.
- Llevar las observaciones dentro del resultado evita un tipo intermedio y permite que SOR y la exportación trabajen sobre el mismo objeto.
- El emparejamiento secuencial es el caso más simple que funciona con un vídeo orbital de fotogramas clave.

## Consecuencias

- La inicialización bi-vista solo aporta las poses 0 y 1 (con escala $\|t_{0 \to 1}\| = 1$). Los puntos iniciales se re-triangulan con la misma función que los nuevos, para tener una única ruta que crea pistas.
- No hay cierre de bucle ni fusión de pistas entre vistas no consecutivas. Si hiciera falta, la opción natural es emparejar contra las últimas *k* vistas.
- Una vista que no se puede registrar (pocas correspondencias 2D-3D o PnP fallido) se salta con un aviso, y la siguiente se empareja contra la última registrada. El bucle devuelve los índices de las vistas registradas.
