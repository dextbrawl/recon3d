# Estrategia híbrida de segmentación de fondo: enmascaramiento 2D previo y filtrado 3D

Decidimos descartar el fondo mediante un enfoque en dos etapas: (1) enmascaramiento 2D en los fotogramas clave antes de la extracción de características, y (2) filtrado espacial estadístico de la nube 3D triangulada.

En lugar de reconstruir toda la escena para recortar el fondo a posteriori en 3D, restringimos la detección SIFT (`mask` en `detectAndCompute`) exclusivamente a la silueta del objeto mediante segmentación clásica (umbralización de color / GrabCut / máscaras precalculadas). Esto evita que las características de fondo dominen el emparejamiento y desvíen la estimación de poses de cámara. La etapa posterior aplica filtrado estadístico de valores atípicos (*Statistical Outlier Removal* con Open3D) para limpiar puntos flotantes generados por imprecisiones en los bordes de la silueta.
