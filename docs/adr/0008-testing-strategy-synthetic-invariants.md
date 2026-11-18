# Estrategia de testing: generadores sintéticos parametrizados y verificación de invariantes

Decidimos que las pruebas de algoritmos de visión y reconstrucción en el repositorio se fundamentarán en generadores de escenas sintéticas en memoria y en la aserción de invariantes geométricos rigurosos, evitando depender de datos reales no controlados o valores mágicos frágiles.

1. **Generador sintético en memoria**: Se construye un fixture central que proyecta puntos 3D conocidos en cámaras virtuales con intrínsecos y extrínsecos exactos. Permite evaluar casos puros (ruido cero) y añadir de forma parametrizada ruido gaussiano en píxeles y valores atípicos (*outliers*) para estresar el estimador RANSAC. Los tests se ejecutan en milisegundos sin acceso a disco.
2. **Aserción de invariantes**: Cada componente se valida mediante propiedades matemáticas universales:
   - Ortonormalidad y determinante unitario en matrices de rotación ($R^T R = I, \det(R) = +1$).
   - Quiralidad estricta (puntos triangulados estrictamente delante de ambas cámaras, $Z > 0$).
   - Restricción epipolar ($\hat{x}_2^T E \hat{x}_1 = 0$) y decrecimiento monótono de la función de coste en Bundle Adjustment.
