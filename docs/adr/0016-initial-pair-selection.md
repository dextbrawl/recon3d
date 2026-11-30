# Selección del par inicial por línea base y no-planaridad

- **Estado**: Aceptada
- **Fecha de resolución**: 2026-11-30

Decidimos que el **par inicial** deje de ser siempre $(0, 1)$. Se mantiene la vista 0 (fija el marco del mundo, ADR-0005) y se busca su pareja $j \in \{1, \dots, 10\}$. Se elige el **primer** $j$ que cumpla las tres condiciones:

1. Ratio de inliers $H/E < 0{,}8$: una homografía no explica la escena casi tan bien como $E$, así que no es plana ni rotación pura.
2. Ángulo de triangulación mediano $\geq 2°$: la línea base es suficiente.
3. Al menos 100 puntos válidos tras triangular (quiralidad y error de reproyección).

Si ningún $j$ cumple, se usa el de mayor puntuación y se avisa en el log. La inicialización usa $\|t_{0 \to j}\| = 1$ solo internamente. Después se registran las vistas en orden de índice: primero $1, \dots, j-1$ y luego $j+1, \dots, N-1$, con la ventana de registro de ADR-0015.

## Motivo

- Con cámara quieta y objeto girando, dos fotogramas clave consecutivos pueden tener muy poca línea base. Una inicialización mal condicionada contamina toda la reconstrucción, y el BA no lo corrige (ADR-0013, "valle casi plano").
- Se eligió el **primer** $j$ válido en lugar del mejor: maximizar la base reduce el solape con las vistas intermedias, que luego se registran por PnP contra los puntos del par inicial.

## Consecuencias

- **Escala**: las poses del resultado se entregan en orden temporal y el BA fija la escala final con la línea base entre las dos primeras vistas registradas en el tiempo ($\|t\| = 1$ entre `poses[0]` y `poses[1]`). Si $j > 1$ y la vista 1 se registra, esa línea base es $0 \to 1$ aunque la inicialización haya usado $0 \to j$. Se descartó fijar la escala con el par inicial porque obligaría al BA y a los consumidores a saber cuál fue $j$.
- El bucle incremental ya no recorre las vistas estrictamente en orden temporal desde la inicialización, por eso la ventana se define por cercanía temporal y no como "últimas registradas".

## Precisiones (2026-11-30, al implementar)

- **Puntuación del caso de reserva**: gana el $j$ que cumple más de los tres criterios; a igualdad, el de mayor ángulo de triangulación mediano.
- **Inliers de $E$** para el ratio $H/E$: los puntos que devuelve la reconstrucción bi-vista (inliers de MAGSAC++ que pasan la quiralidad). Los de $H$: inliers de `cv2.findHomography` (RANSAC) con el mismo umbral en píxeles.
- **Escala también a la salida del bucle incremental**: `reconstruct_incremental` reordena poses y observaciones en orden temporal y reescala poses y puntos para que $\|t\| = 1$ entre `poses[0]` y `poses[1]`, así que su resultado ya cumple la convención de ADR-0005 antes del BA.
