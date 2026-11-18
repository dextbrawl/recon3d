# Calibración previa de cámara y desdistorsión inmediata en la ingesta

Decidimos que todo el pipeline de reconstrucción operará bajo el modelo de cámara calibrada, asumiendo una matriz intrínseca $K$ y coeficientes de distorsión de lente conocidos a priori mediante calibración con patrón (tablero de ajedrez o ChArUco). Los fotogramas se desdistorsionan inmediatamente en la fase de ingesta.

Esta decisión descarta la autocalibración en línea (*uncalibrated SfM*) y la estimación heurística de focales desde metadatos EXIF. Al rectificar la distorsión a la entrada y fijar $K$, el pipeline trabaja directamente en coordenadas normalizadas de cámara y con la matriz esencial $E$ (5 grados de libertad) en lugar de la fundamental $F$ (7 grados de libertad), eliminando derivas de focal y ambigüedades proyectivas durante el registro incremental y el Bundle Adjustment.

### Protocolo de captura: cámara en órbita
La captura de vídeo se realiza exclusivamente mediante la cámara orbitando suavemente alrededor del objeto estático (~360°). Se descarta explícitamente el uso de mesa giratoria (*turntable*) con cámara estática: en una mesa giratoria, el objeto rota mientras el fondo de la habitación permanece inmóvil respecto a la cámara, lo que genera dos campos de movimiento independientes y viola el supuesto geométrico básico de escena estandarizada de SfM.
