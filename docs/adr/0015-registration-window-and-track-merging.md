# Ventana de registro y fusión de pistas

- **Estado**: Aceptada (modifica el punto 3 y las consecuencias de ADR-0012)
- **Fecha de resolución**: 2026-11-30

Decidimos que cada vista nueva $k$ no se empareje solo con la última registrada, sino con su **ventana de registro**: las $M = 5$ vistas ya registradas más cercanas a $k$ por índice temporal. Las vistas se siguen registrando en orden de índice.

1. **Registro (PnP)**: se emparejan los descriptores de $k$ con los de cada vista de la ventana, y las correspondencias 2D-3D de todas ellas se juntan. Si un keypoint de $k$ apunta a puntos 3D distintos según la vista, se usa el de la vista más cercana en el tiempo. RANSAC descarta los incoherentes.
2. **Mapeo (triangulación)**: se triangula $k$ contra cada vista de la ventana, de la más cercana a la más lejana, y se saltan los keypoints que ya tienen punto 3D en cualquiera de las dos vistas. Así una pista que se pierde en $k-1$ y reaparece en $k-2$ se prolonga en lugar de duplicarse.

## Motivo

- **Cadena frágil, medida con vídeo real**: con emparejamiento solo contra la última vista, basta una vista que no se pueda registrar (por ejemplo, el canto blanco de las hojas con ~150 rasgos SIFT) para que ninguna posterior se registre. Es lo que cortaba el vídeo 2 en la vista 49 de 90.
- **Puntos duplicados**: un punto que no se ve en $k-1$ se triangulaba de nuevo como punto distinto, lo que debilita el BA y genera capas duplicadas en la nube.
- Se descartaron emparejar contra **todas** las vistas registradas (coste cuadrático y emparejamientos espurios con la cara opuesta del objeto) y **reintentar al final** las vistas saltadas (no evita los duplicados).

## Consecuencias

- El emparejamiento cuesta ~$M$ veces más por vista, lo cual es asumible frente al BA.
- Sigue sin haber cierre de bucle. La deriva acumulada se evaluará con el benchmark antes de decidir si hace falta BA intermedio o cierre de bucle.
