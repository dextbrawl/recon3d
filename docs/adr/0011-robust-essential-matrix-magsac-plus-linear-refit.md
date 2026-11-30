# Estimación robusta de E: MAGSAC++ para inliers + reajuste lineal de 8 puntos en float64

- **Estado**: Sustituida por ADR-0014 (2026-11-30): el reajuste de 8 puntos degenera ante escenas casi planas
- **Fecha de resolución**: 2026-11-21

Decidimos estimar la matriz esencial en dos etapas dentro de `estimate_two_view_geometry`:

1. **Clasificación robusta de inliers** con `cv2.findEssentialMat(method=cv2.USAC_MAGSAC)` (MAGSAC++, algoritmo de 5 puntos con optimización local). El método queda expuesto como parámetro `method` por si se quiere comparar con `cv2.RANSAC`.
2. **Reajuste por mínimos cuadrados** de $E$ sobre todos los inliers con el algoritmo lineal de 8 puntos en coordenadas normalizadas $\hat{x} = K^{-1}[u, v, 1]^T$, implementado en NumPy `float64`, y proyección a la variedad esencial (valores singulares $(1, 1, 0)$).

## Motivo

Medido sobre 20 escenas sintéticas (cubo, 300 puntos, ruido de 0,5 px y 20 % de outliers), con el error de rotación en percentiles p50 / p90 / máx:

| Estimador | p50 | p90 | máx | Ruido cero ($\max\lvert R - R_{GT}\rvert$) |
|---|---|---|---|---|
| `cv2.RANSAC` (muestra mínima) | 1,27° | 2,73° | 3,63° | ~1e-15 |
| `cv2.USAC_MAGSAC` solo | 0,21° | 0,40° | 0,56° | ~1e-6 |
| MAGSAC++ + 8 puntos `float64` | 0,24° | 0,44° | 0,87° | ~1e-15 |

- El RANSAC clásico devuelve el modelo de la mejor muestra mínima, sin reajustarlo sobre el consenso, y por eso es poco preciso con ruido.
- Las rutas USAC de OpenCV 5 refinan en precisión simple, lo que impide recuperar la pose a precisión de máquina con ruido cero (criterio de ADR-0008 y del Ticket 3).
- La combinación cumple ambos requisitos. Además separa de forma pedagógica *qué puntos son fiables* (etapa robusta) de *cuál es el mejor modelo para ellos* (mínimos cuadrados).

## Consecuencias

- Si hay menos de 8 inliers, se conserva la $E$ del estimador robusto.
- El refinamiento óptimo (no lineal, sobre el error de reproyección) queda para el Bundle Adjustment (Ticket 8).
