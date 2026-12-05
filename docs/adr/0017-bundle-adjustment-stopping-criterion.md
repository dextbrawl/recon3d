# Criterio de parada del Bundle Adjustment

- **Estado**: Aceptada
- **Fecha de resolución**: 2026-12-05

Decidimos que cada etapa del BA (lineal y robusta) pare con `ftol = 1e-5` y como mucho 200 evaluaciones de la función de residuos. Hasta ahora se usaban los valores por defecto de SciPy: `ftol = 1e-8` y sin tope (100 × número de parámetros). Los dos valores son parámetros de `bundle_adjust` y de `ReconstructionConfig` (`ba_ftol`, `ba_max_nfev`).

## Motivo

En vídeo real el BA tardaba unos 30–35 minutos por vídeo (libro3: 56 012 evaluaciones en la etapa robusta). El diagnóstico se hizo con el problema real volcado a disco justo antes del BA:

| Variante | libro2 (59 vistas, 12 388 puntos) | libro3 (34 vistas, 4922 puntos) |
|---|---|---|
| `ftol = 1e-8`, sin tope | ~36 min, RMSE 0,342 px | ~32 min, RMSE 0,313 px |
| `ftol = 1e-6`, sin tope | 93 s, RMSE 0,342 px | 100 s, RMSE 0,313 px |
| `ftol = 1e-5` | 34 s, RMSE 0,342 px | 8,5 s, RMSE 0,310 px |

- El óptimo se alcanza en unas 50–150 evaluaciones. Después, los pasos inexactos de TRF con `lsmr` siguen bajando el coste ~1e-6 relativo por paso, así que `ftol = 1e-8` no se cumple nunca.
- En esa cola la reconstrucción se desplaza por un **valle casi plano** del coste (como en ADR-0013): el RMSE no cambia en la cuarta cifra, pero las cámaras se mueven hasta ~1° respecto a una ejecución de 3000 evaluaciones. Los datos no fijan esa dirección (es la misma deriva que trata #27), así que seguir iterando no da una solución mejor, solo otra igual de buena.
- Se descartaron otras causas, probando una variable cada vez: fijar la escala global (gauge) no cambia nada, `x_scale = 1` empeora el resultado y más iteraciones internas de `lsmr` no ayudan.
- El tope de 200 es una red de seguridad. Con `ftol = 1e-5` las dos etapas paran por convergencia antes de llegar a él en los dos vídeos.

## Consecuencias

- El BA pasa de ~35 min a menos de 40 s por vídeo, con el mismo RMSE.
- Las poses pueden diferir ~1° de las que daría una optimización mucho más larga. No es un error medible con los datos; la deriva de verdad se resuelve con cierre de bucle (#27), no con más iteraciones.
- Los tests sintéticos de calidad del BA (punto fijo exacto, RMSE al nivel del ruido, gauge) siguen pasando con los nuevos valores.
