# Convenciones geométricas: poses mundo a cámara, formas de arrays y escala relativa

Decidimos fijar de manera estricta e inmutable en el pipeline las siguientes convenciones geométricas:

1. **Pose de cámara**: Se adopta la convención Mundo a Cámara ($T_{w \to c} = [R \mid t]$), donde un punto 3D se transforma como $X_c = R X_w + t$ y se proyecta como $x \sim K X_c$. El centro de la cámara en el mundo se calcula como $C = -R^T t$. Esta convención alinea el sistema directamente con OpenCV (`solvePnP`, `projectPoints`), COLMAP y la literatura epipolar estándar.
2. **Forma de arrays de coordenadas**: Se imponen de forma canónica dimensiones `(N, 2)` para coordenadas en imagen `[u, v]` y `(N, 3)` para coordenadas 3D `[x, y, z]`. Cualquier formato secundario exigido por llamadas legacy a OpenCV debe ser adaptado internamente y no exponerse en interfaces públicas.
3. **Intrínsecos y distorsión**: Habiéndose resuelto la desdistorsión a la entrada (ADR-0002), el vector de coeficientes de distorsión es nulo ($D = 0$) en todo el núcleo de SfM y optimización, operando con proyección lineal pura.
4. **Escala**: Las coordenadas tridimensionales operan en escala relativa arbitraria impuesta por la normalización $\|t_{0 \to 1}\| = 1.0$. Aquí "1" es la segunda vista registrada en orden temporal, que no tiene por qué coincidir con la pareja del par inicial (ADR-0016).
