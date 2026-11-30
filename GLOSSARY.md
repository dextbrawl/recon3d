# recon3d

Estudio de visión por computador para reconstrucción 3D monocular de objetos a partir de vídeo, descartando el fondo y exportando nubes de puntos.

## Lenguaje

**Reconstrucción monocular**:
Estimación de la estructura geométrica 3D y la trayectoria de cámara a partir de una única secuencia visual sin sensores de profundidad activos ni cámara estéreo calibrada.
_Avoid_: Reconstrucción estéreo, captura RGB-D.

**Nube de puntos dispersa**:
Conjunto de coordenadas 3D trianguladas a partir de correspondencias geométricas de características 2D emparejadas entre fotogramas clave.
_Avoid_: Nube densa, malla poligonal, superficie volumétrica.

**Fotograma clave (Keyframe)**:
Fotograma seleccionado de la secuencia de vídeo por aportar suficiente línea base (paralaje) y solapamiento visual respecto a los fotogramas previos.
_Avoid_: Cuadro arbitrario, fotograma continuo.

**Matriz de intrínsecos ($K$)**:
Matriz $3 \times 3$ que describe los parámetros geométricos internos de la cámara (distancias focales $f_x, f_y$ y punto principal $c_x, c_y$) bajo el modelo estenopeico (*pinhole*).
_Avoid_: Matriz de proyección completa, metadatos EXIF aproximados.

**Matriz esencial ($E$)**:
Matriz $3 \times 3$ de rango 2 que codifica la restricción epipolar métrica entre dos vistas calibradas ($E = [t]_\times R$), relacionando puntos en coordenadas normalizadas de cámara.
_Avoid_: Matriz fundamental ($F$).

**Desdistorsión**:
Transformación geométrica aplicada a los fotogramas en la ingesta que corrige la distorsión radial y tangencial de la lente para ajustar la imagen al modelo estenopeico ideal.
_Avoid_: Rectificación epipolar, corrección de perspectiva.

**Máscara de primer plano**:
Imagen binaria 2D donde los valores activos indican la región ocupada por el objeto de interés, restringiendo la detección y emparejamiento de características exclusivamente a su superficie.
_Avoid_: Canal alfa crudo, mapa de saliencia.

**Filtrado de valores atípicos (Outlier removal)**:
Eliminación espacial de puntos 3D aislados o ruidosos mediante análisis estadístico de distancias a vecinos o conectividad en nube de puntos.
_Avoid_: Diezmado de puntos, muestreo aleatorio.

**Pista de visibilidad (Point track)**:
Conjunto de observaciones 2D, en distintas vistas, de un mismo punto 3D. Se almacena como filas `(cámara, punto, píxel)` de la tabla `Observations` (ADR-0012).
_Avoid_: Trayectoria (reservado para la secuencia de poses de cámara), tracking de flujo óptico.

**Par inicial**:
Pareja de fotogramas clave con la que arranca la reconstrucción incremental: la vista 0 y la primera vista posterior con línea base suficiente y escena no explicable por una homografía.
_Avoid_: Primer par, par (0, 1).

**Ventana de registro**:
Conjunto de vistas ya registradas más cercanas en el tiempo a una vista nueva, contra las que esta se empareja para registrarse y triangular nuevas pistas.
_Avoid_: Vista anterior, vecindad espacial.

**Registro de una vista**:
Estimación de la pose de un fotograma clave nuevo dentro del marco de la reconstrucción existente, mediante PnP sobre correspondencias 2D-3D heredadas de las pistas.
_Avoid_: Registro de imágenes 2D (homografías), alineación de nubes.

**Escala arbitraria**:
Factor de escala dimensional no métrico inherente a la reconstrucción monocular pura, determinado por la convención de norma unitaria asignada a la primera línea base.
_Avoid_: Escala desconocida, dimensión no calibrada.

**Marco de referencia del mundo**:
Sistema de coordenadas 3D euclídeo global de la reconstrucción, fijado de forma canónica en la pose del primer fotograma clave.
_Avoid_: Sistema absoluto, coordenadas globales GPS.

**Transformación mundo a cámara ($T_{w \to c}$)**:
Matriz euclídea compuesta por una rotación $R$ y un vector de traslación $t$ que mapea coordenadas 3D del sistema global al sistema de la cámara ($X_c = R X_w + t$).
_Avoid_: Matriz cámara a mundo, pose extrínseca invertida.

**Centro óptico ($C$)**:
Coordenada 3D del punto nodal de la cámara expresada en el marco de referencia del mundo, computada como $C = -R^T t$.
_Avoid_: Traslación directa $t$, foco geométrico.

**Punto 2D**:
Coordenada continua sobre el plano de imagen expresada como par `[u, v]` (columna horizontal, fila vertical) en arrays de dimensiones `(N, 2)`.
_Avoid_: Coordenada matricial `(fila, columna)`, array transpuesto `(2, N)`.

**Punto 3D**:
Coordenada euclídea en el espacio tridimensional expresada como terna `[x, y, z]` en arrays de dimensiones `(N, 3)`.
_Avoid_: Vector columna `(3, 1)`, array transpuesto `(3, N)`.

**Resultado de reconstrucción (`ReconstructionResult`)**:
Estructura inmutable del dominio que encapsula las poses de cámara estimadas, las coordenadas 3D y colores de la nube de puntos y sus métricas de reproyección asociadas.
_Avoid_: Modelo de escena heterogéneo, grafo mutable de SfM.

**Test de quiralidad (Cheirality check)**:
Verificación geométrica que exige que los puntos 3D triangulados posean profundidad positiva ($Z > 0$) situándose estrictamente por delante de los planos focales de las cámaras que los observan.
_Avoid_: Filtrado de visibilidad, recorte de frustum.

**Alineación de similitud Sim(3)**:
Transformación rígida de 7 grados de libertad (rotación, traslación y factor de escala isotrópico mediante método de Umeyama) empleada para superponer dos reconstrucciones monoculares y evaluar sus errores métricos.
_Avoid_: Transformación afín, alineación ICP sin reescalado.

**Error de reproyección**:
Distancia euclídea en píxeles entre la posición de una característica detectada en la imagen 2D y la proyección perspectiva del punto 3D triangulado.
_Avoid_: Error geométrico tridimensional, residuo de emparejamiento epipolar.

**Error Absoluto de Trayectoria (ATE)**:
Métrica cuadrática media de la desviación en posición entre los centros de cámara reconstruidos y las cámaras de referencia tras aplicar alineación de similitud Sim(3).
_Avoid_: Error relativo de pose, deriva odimétrica instantánea.

**Distancia de Chamfer**:
Discrepancia geométrica simétrica entre dos nubes de puntos calculada como la suma de las distancias medias a los vecinos más cercanos, desacoplada de la densidad total de puntos.
_Avoid_: Distancia de Hausdorff, diferencia punto a plano.

**Escena sintética**:
Entorno geométrico virtual en memoria generado analíticamente con puntos 3D y cámaras con *ground truth* exacto para pruebas unitarias deterministas y libres de ruido.
_Avoid_: Mock de imagen pregrabada, render fotorrealista lento.

**Invariante geométrico**:
Propiedad matemática formal que una estimación geométrica debe verificar de manera exacta (ej. ortonormalidad de matrices $SO(3)$, profundidad positiva por quiralidad o restricción epipolar) para considerarse válida.
_Avoid_: Umbral mágico empírico, prueba de regresión visual difusa.

**Rebanada vertical (Tracer bullet)**:
Implementación funcional mínima de extremo a extremo que conecta todas las capas de la arquitectura (ingesta, estimación y exportación a disco) para verificar interfaces y flujo de datos temprano.
_Avoid_: Prototipo desechable, mock o stub parcial.

**Reconstrucción bi-vista**:
Estimación de la pose relativa y triangulación 3D inicial calculada a partir de exactamente dos fotogramas clave mediante la descomposición de la matriz esencial.
_Avoid_: SfM incremental multi-vista, estéreo rectificado.

**Línea base (Baseline)**:
Distancia espacial euclídea entre los centros ópticos de dos cámaras; si es insuficiente o nula (rotación pura), la triangulación degenera geométricamente.
_Avoid_: Desplazamiento temporal de frames, velocidad angular.

**Varianza del Laplaciano**:
Métrica de alta frecuencia aplicada al plano de luminancia de la imagen utilizada para medir la nitidez y descartar fotogramas afectados por desenfoque de movimiento (*motion blur*).
_Avoid_: Filtro Sobel crudo, detección de bordes Canny.

**Reconstrucción 3D cruda**:
Nube de puntos tridimensional obtenida directamente del motor de reconstrucción tras descartar el fondo y valores atípicos, entregada sin algoritmos de densificación artificial ni reducción/diezmado de puntos.
_Avoid_: Nube reducida, nube post-procesada semánticamente.

**Trayectoria orbital**:
Movimiento relativo continuo entre cámara y objeto en el que la cámara describe, en el marco del objeto, una órbita suave a su alrededor. Puede lograrse moviendo la cámara o girando el objeto ante una cámara fija, siempre que la escena estática quede fuera de la máscara de primer plano.
_Avoid_: Barrido panorámico (rotación pura), captura con fondo estático dentro de la máscara.

