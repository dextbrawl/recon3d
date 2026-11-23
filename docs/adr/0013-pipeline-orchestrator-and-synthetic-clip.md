# Orquestador del pipeline multi-vista y clip sintético renderizado por trazado de rayos

- **Estado**: Aceptada
- **Fecha de resolución**: 2026-11-23

Decidimos, para el Ticket 11A (#13):

1. **Entrada**: `reconstruct(keyframes: list[Keyframe], output_dir, config)` recibe fotogramas clave ya ingeridos (desdistorsionados, con máscara y $K$). La ingesta desde vídeo y calibración queda en el CLI (`scripts/reconstruct_video.py`), que encadena `ingest_video → reconstruct`.
2. **Etapas**: SIFT enmascarado → bucle incremental (ADR-0012) → Bundle Adjustment → SOR → exportación de `reconstruction.ply`, `reconstruction.npz` y `metadata.json`. El SOR va **después** del BA: una sola pasada de cada uno.
3. **Clip sintético**: las imágenes de prueba se generan por **trazado de rayos analítico** contra una esfera o un cubo rotado. A cada punto de la superficie se le asigna un color con una textura 3D procedural (suma de ondas planas aleatorias, en el marco del objeto). La máscara es la silueta erosionada unos píxeles. Solo usa NumPy y OpenCV y es determinista.
4. **Entregables**: `scripts/reconstruct_video.py` (vídeo real) y un modo de clip renderizado en `scripts/demo_synthetic.py`.

## Motivo (medido al prototipar)

En el grilling se eligieron *splats* texturizados, pero el prototipo los descartó:

| Render | Emparejamientos 0→1 | Error epipolar GT (mediana) | Error de dirección de $t_{01}$ |
|---|---|---|---|
| Splats *billboard* (siempre de cara a la cámara) | 271 | — | todos los puntos rechazados |
| Cuadrados 3D tangentes y solapados | 89 | 0,57 px (34 % > 1 px) | 5–43° |
| Trazado de rayos, esfera, textura fina | 610 | 0,05 px | 1,6° |

- Un *billboard* gira con la cámara, así que sus esquinas no son puntos 3D fijos.
- Los cuadrados solapados crean uniones en T y bordes de silueta que tampoco lo son.
- La superficie continua sí da rasgos geométricamente consistentes. Con 10 vistas registra 10/10 y el ATE tras el BA es 0,0025 (en unidades de la primera línea base).

## Consecuencias y lecciones (también aplican al vídeo real)

- **Plano dominante**: un cubo visto de frente solo muestra una cara, y $E$ es degenerada ante planos (ADR-0010). Medido: error de 70–87° en $t$. Por eso el cubo sintético se rota (40° en Y, 25° en X) para que se vean varias caras.
- **Textura**: con una textura de baja frecuencia (manchas grandes) SIFT apenas detecta rasgos. Con 18 keypoints, $t$ sale con un error de 120°.
- **Objeto pequeño en el encuadre**: con pocas correspondencias, $E$ cae en una solución equivocada ("avanzar" en lugar de "desplazarse de lado") que reproyecta casi igual de bien. Después, el BA avanza muy despacio por ese valle casi plano (más de 18 000 evaluaciones). Un BA lento es síntoma de una inicialización mal condicionada, no de un problema de rendimiento.
