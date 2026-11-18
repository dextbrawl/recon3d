# Matriz de riesgos, supuestos de captura y mitigaciones

Decidimos explicitar formalmente los supuestos físicos y las mitigaciones ante riesgos conocidos de la visión computacional clásica:

1. **Textura y propiedades ópticas**: El pipeline asume superficies rígidas, no especulares y con abundante textura visual. Se implementa una guarda de fallo temprano en la extracción de características (abortar si el número de inliers SIFT es $< 50$), evitando errores matemáticos oscuros aguas abajo.
2. **Desenfoque y paralaje degenerado**: La ingesta de vídeo incorpora filtrado automático de calidad:
   - Descarte de fotogramas borrosos mediante el umbral de varianza del Laplaciano.
   - Descarte de fotogramas con rotación pura o línea base insuficiente mediante comprobación de flujo óptico mínimo antes de promoverlos a fotogramas clave (*keyframes*).
   - Supuesto de captura en órbita: la cámara describe una trayectoria orbital continua alrededor del objeto estático. Se descarta la mesa giratoria (*turntable*) con cámara estática para evitar campos de movimiento incompatibles entre el objeto y la escena estática circundante.
3. **Desacoplamiento de GPU e IA**: El MVP se ejecuta al 100% en CPU con librerías estándar permisivas (OpenCV, NumPy, SciPy, Open3D). Cualquier modelo posterior de aprendizaje profundo se confinará en paquetes aislados sin alterar el entorno base ni las dependencias de producción.
4. **Licencias de software**: Se valida que todas las dependencias del MVP poseen licencias de código abierto permisivas (Apache 2.0, BSD, MIT).
