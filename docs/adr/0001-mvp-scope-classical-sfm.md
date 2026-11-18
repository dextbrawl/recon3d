# Acotación del MVP a SfM clásico monocular offline con nube dispersa

Decidimos acotar el MVP estrictamente al Carril 1 (Structure from Motion clásico incremental con OpenCV y SciPy) a partir de vídeo monocular pregrabado en batch, produciendo una reconstrucción 3D cruda (nube de puntos dispersa filtrada de fondo y valores atípicos, sin densificar ni reducir).

Quedan explícitamente fuera del MVP la captura en tiempo real con cámara en vivo, la densificación de nubes de puntos mediante Multi-View Stereo (MVS) y cualquier modelo de aprendizaje automático o redes neuronales (DUSt3R, MASt3R, SAM). Esta decisión prioriza el dominio de los fundamentos geométricos epipolares (calibración, homografías, matriz esencial, PnP y Bundle Adjustment), la ausencia de dependencias pesadas de GPU y la validación temprana del pipeline extremo a extremo.

### Consecuencia sobre la densidad y el carril aprendido futuro
Al fijar que `recon3d` entrega la reconstrucción cruda (sin forzar densificación MVS en el carril clásico ni diezmado artificial en el carril aprendido), ambos carriles entregan su densidad natural directamente. Esto aligera enormemente la complejidad arquitectónica del proyecto: la aproximación y reducción de puntos queda confinada exclusivamente en el consumidor externo.
