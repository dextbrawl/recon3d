# Matriz de riesgos, supuestos de captura y mitigaciones

Decidimos explicitar formalmente los supuestos físicos y las mitigaciones ante riesgos conocidos de la visión computacional clásica:

1. **Textura y propiedades ópticas**: El pipeline asume superficies rígidas, no especulares y con abundante textura visual. Se implementa una guarda de fallo temprano en la extracción de características (abortar si el número de inliers SIFT es $< 50$), evitando errores matemáticos oscuros aguas abajo.
2. **Desenfoque y paralaje degenerado**: La ingesta de vídeo incorpora filtrado automático de calidad:
   - Descarte de fotogramas borrosos mediante el umbral de varianza del Laplaciano.
   - Descarte de fotogramas con rotación pura o línea base insuficiente mediante comprobación de flujo óptico mínimo antes de promoverlos a fotogramas clave (*keyframes*).
   - Supuesto de captura en órbita: la cámara describe una trayectoria orbital continua alrededor del objeto estático. Se descarta la mesa giratoria (*turntable*) con cámara estática para evitar campos de movimiento incompatibles entre el objeto y la escena estática circundante.
3. **Desacoplamiento de GPU e IA**: El MVP se ejecuta al 100% en CPU con librerías estándar permisivas (OpenCV, NumPy, SciPy, Open3D). Cualquier modelo posterior de aprendizaje profundo se confinará en paquetes aislados sin alterar el entorno base ni las dependencias de producción.
4. **Licencias de software**: Se valida que todas las dependencias del MVP poseen licencias de código abierto permisivas (Apache 2.0, BSD, MIT).

## Enmienda (2026-11-30): métricas dentro de la máscara y plato giratorio

Las primeras grabaciones reales (webcam fija, libro girando sobre un plato, fondo verde) obligan a revisar el punto 2:

- **Plato giratorio admitido si el fondo queda fuera de la máscara.** Si la máscara de primer plano excluye toda la escena estática, el movimiento relativo entre cámara y objeto es geométricamente equivalente a una trayectoria orbital. Lo que sigue excluido es que la parte estática de la escena (fondo, base fija del plato) entre en la máscara.
- **Nitidez y flujo óptico se miden solo dentro de la máscara**, erosionada 5 px para no contar el borde de la silueta. Con el fondo liso, la varianza del Laplaciano de la imagen entera hacía parecer borrosos todos los fotogramas, y el flujo óptico de la imagen entera (dominado por el fondo quieto) hacía que el espaciado de fotogramas clave y el aviso de rotación pura no tuvieran sentido.
- **Se descartan los fotogramas cuya máscara cubra menos del 1 % de la imagen.**
- **Umbral de nitidez por defecto: se mantiene en 100**, ahora medido dentro de la máscara. Medición (30-11-2026, webcam del MacBook a 1280x720, `--stride 5`, fondo HSV `35,60,40:85,255,255`):

  | Vídeo | Fotogramas | Imagen entera p5 / p50 | Dentro de la máscara p5 / p50 / mín. |
  |---|---|---|---|
  | `object_orbit2.mov` | 226 | 32 / 71 | 53 / 338 / 7 |
  | `objetc_orbit3.mov` | 177 | 39 / 74 | 201 / 338 / 118 |

  Dentro de la máscara hay un hueco entre ~55 y 118: por debajo solo quedan los 17 fotogramas finales de `object_orbit2.mov` (fin de la grabación, la cámara deja de apuntar al fondo verde y la máscara cubre una pared lisa). Con 100 se descartan esos y ningún fotograma válido; sobre la imagen entera, en cambio, 100 descartaba más de la mitad de los buenos.
