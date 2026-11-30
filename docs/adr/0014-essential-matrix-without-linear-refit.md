# Matriz esencial de MAGSAC++ sin reajuste lineal de 8 puntos

- **Estado**: Aceptada (sustituye a ADR-0011)
- **Fecha de resolución**: 2026-11-30

Decidimos eliminar el reajuste lineal de 8 puntos que ADR-0011 aplicaba tras MAGSAC++. `estimate_two_view_geometry` usa directamente la $E$ del estimador robusto (5 puntos con optimización local) y la precisión fina queda en manos del Bundle Adjustment.

## Motivo

- **El algoritmo de 8 puntos degenera ante escenas planas.** Con todos los puntos 3D en un plano, el sistema lineal $A\,\mathrm{vec}(E) = 0$ pierde rango y su núcleo deja de tener una única solución, así que el vector singular elegido es arbitrario. El de 5 puntos no tiene esta degeneración. Un libro visto casi de frente es prácticamente un plano.
- **Medido con vídeo real** (webcam del MacBook, libro sobre plato giratorio, 30-11-2026):

| Vídeo | Con reajuste | Sin reajuste |
|---|---|---|
| `objetc_orbit3.mov` | 2/76 vistas, 17 puntos | 32/76 vistas, 4518 puntos, RMSE BA 0,27 px |
| `object_orbit2.mov` | — | 49/90 vistas, 10 821 puntos, RMSE BA 0,25 px |

- La ventaja que justificaba el reajuste en ADR-0011 era la precisión de máquina (~1e-15) con ruido cero en escenas sintéticas, que no son planas. Con ruido realista su p50 era incluso peor que el de MAGSAC solo (0,24° frente a 0,21°).

## Consecuencias

- Con ruido cero, la pose bi-vista solo se recupera hasta la precisión interna de USAC (~1e-6, precisión simple). Las tolerancias de los tests sintéticos sin ruido pasan a `1e-5` para la pose y `1e-4` para los puntos. ADR-0008 sigue vigente: se comprueban invariantes, pero con esa tolerancia en esta etapa.
- Un test sintético con una escena casi plana documenta la degeneración: el reajuste lineal falla y la ruta actual no.
- El parámetro `method` (MAGSAC++ frente a RANSAC) se mantiene.
