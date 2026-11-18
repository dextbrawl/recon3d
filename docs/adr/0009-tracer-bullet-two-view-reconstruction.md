# Primera rebanada vertical: reconstrucción bi-vista calibrada extremo a extremo

Decidimos que el primer hito de implementación funcional (*tracer bullet*) consistirá en una reconstrucción calibrada de dos vistas (2 fotogramas clave), atravesando todas las capas del sistema desde la ingesta hasta la exportación de un archivo `.ply`.

En lugar de posponer la verificación integral hasta tener el motor SfM incremental completo de $N$ vistas con PnP y Bundle Adjustment global, la rebanada bi-vista valida tempranamente:
1. Ingesta de fotogramas desdistorsionados con máscaras 2D.
2. Extracción SIFT enmascarada y emparejamiento con *ratio test* de Lowe.
3. Estimación robusta de la matriz esencial $E$ con RANSAC y descomposición con desambiguación de quiralidad (`recoverPose`).
4. Triangulación de coordenadas 3D, muestreo de color RGB y cálculo de error de reproyección.
5. Exportación de la nube resultante en formato PLY legible por visores 3D.

Esta base verificada servirá como ancla para iterar incrementalmente en las siguientes rebanadas.
