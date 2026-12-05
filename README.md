# recon3d

Reconstrucción 3D monocular de un objeto a partir de vídeo. El programa calcula una **nube de puntos 3D** del objeto, sin el fondo, y la exporta a PLY, NPZ y `metadata.json`.

Primero se hace con visión clásica (Structure from Motion con OpenCV). Los modelos aprendidos vendrán después. Es un proyecto de aprendizaje, así que el código prioriza la claridad.

- [Instalación](#instalación)
- [Probar lo que ya funciona (demo sintética)](#probar-lo-que-ya-funciona-demo-sintética)
- [Tutorial: calibrar la cámara](#tutorial-calibrar-la-cámara)
- [Tutorial: grabar el objeto](#tutorial-grabar-el-objeto)
- [Tutorial: reconstruir tu vídeo](#tutorial-reconstruir-tu-vídeo)
- [Estado del proyecto](#estado-del-proyecto)
- [Desarrollo](#desarrollo)

---

## Instalación

Requisitos: macOS o Linux, [uv](https://docs.astral.sh/uv/) y Python 3.12. En macOS, Open3D necesita `libusb`.

```bash
brew install libusb        # solo macOS, para el visor Open3D
uv sync                    # instala dependencias en .venv
uv run pytest              # comprueba que todo está en verde
```

---

## Probar lo que ya funciona (demo sintética)

No necesita cámara. Crea un objeto virtual y dos cámaras virtuales, y genera correspondencias con ruido y un 20 % de emparejamientos erróneos. Con eso reconstruye la nube, la filtra, la exporta y la abre en un visor 3D:

```bash
uv run python scripts/demo_synthetic.py
uv run python scripts/demo_synthetic.py --shape cylinder --points 3000 --noise 1.0
uv run python scripts/demo_synthetic.py --no-view          # solo exporta, sin ventana
```

Qué verás:

- **Puntos grises**: la forma real (ground truth).
- **Puntos de color**: la reconstrucción. Van de azul a rojo según el error de reproyección: azul es bajo y rojo es alto.
- **Pirámides**: las cámaras. La verde es la cámara 0 y la naranja la cámara 1.

En el visor: arrastra con el ratón para girar, usa la rueda para el zoom y pulsa `Q` para cerrar.

La terminal imprime el error de rotación de la cámara y la distancia de la nube a la forma real. Los ficheros quedan en `output/demo/` (`cloud.ply`, `cloud.npz`, `metadata.json`), y `cloud.ply` se puede abrir también en MeshLab, CloudCompare o Blender.

### Pipeline completo sobre imágenes renderizadas (`--clip`)

Este modo genera **imágenes** de una esfera o un cubo inclinado con textura, vistos por una cámara que orbita. Luego pasa esas imágenes por el pipeline completo, el mismo que usará tu vídeo: SIFT con máscara, SfM incremental, Bundle Adjustment, filtro de outliers y exportación.

```bash
uv run python scripts/demo_synthetic.py --clip                       # cubo, 10 vistas
uv run python scripts/demo_synthetic.py --clip --shape sphere --views 12
```

Las imágenes quedan en `output/demo_clip/frames/` (así ves lo que ve SIFT) y la nube en `output/demo_clip/reconstruction.ply`. La terminal compara con la verdad: el ATE tras alinear con Sim(3) y el error de rotación de las cámaras. El visor muestra la nube con los colores de la textura y todas las cámaras.

---

## Tutorial: calibrar la cámara

La calibración mide los **intrínsecos** de tu cámara: la focal y el centro óptico (matriz `K`) y la distorsión de la lente (`D`). Sin ellos no se puede reconstruir en 3D. Se hace **una vez por cámara y modo de grabación**.

### Regla de oro: misma cámara, mismo modo y misma resolución

`K` solo es válida para **la resolución y el modo exactos** con los que calibras. En un móvil, el modo *Foto* (4:3) y el modo *Vídeo* (16:9) recortan el sensor de forma distinta y dan `K` distintas. Por eso:

> **Calibra grabando un VÍDEO del tablero, en el mismo modo y resolución que usarás para grabar el objeto.**

El script admite directamente vídeo. También acepta una carpeta de fotos, pero solo sirve si el objeto también se va a fotografiar en ese mismo modo.

### 1. Elige y fija los ajustes de cámara (antes de nada)

| Ajuste | Valor recomendado | Por qué |
|---|---|---|
| Resolución | **1920×1080 (1080p)** a 30 fps | Suficiente detalle y procesamiento rápido. 4K también vale, pero es más lento |
| Orientación | **Horizontal**, siempre la misma | Si la cambias, la imagen rota y `K` deja de valer |
| Lente | La principal (1×). **Sin zoom** | Cada lente o zoom tiene su propia `K` |
| Cambio automático de lente | **Desactivado** (iPhone: *Ajustes > Cámara > Control de macro*) | El móvil puede saltar a la lente gran angular de cerca sin avisar |
| Estabilización de vídeo | **Desactivada** (iPhone: modo *Acción* off y *Estabilización mejorada* off) | La estabilización digital recorta y mueve la imagen en cada fotograma |
| Enfoque y exposición | **Bloqueados** (en el móvil, mantén pulsado sobre la imagen: *Bloqueo AE/AF*) | El enfoque cambia ligeramente la focal |
| Formato | El que salga (`.mov` / `.mp4`). Si usas fotos: **JPG**, no HEIC | OpenCV no lee HEIC (iPhone: *Ajustes > Cámara > Formatos > Más compatible*) |

Usa **exactamente estos ajustes** también al grabar el objeto.

### 2. Imprime el tablero

- **Patrón**: tablero de ajedrez de **10 × 7 casillas**, que son **9 × 6 esquinas interiores**. Es el valor por defecto del script. Las esquinas interiores son los puntos donde se tocan cuatro casillas; no cuentan los bordes del tablero.
- **Tamaño**: casillas de **25 mm**. El tablero mide 250 × 175 mm y cabe en un **A4 en horizontal** con margen blanco alrededor.
- **Dónde conseguirlo**:
  - [calib.io pattern generator](https://calib.io/pages/camera-calibration-pattern-generator): *Target Type: Checkerboard*, *Rows: 7*, *Columns: 10*, *Checker Width: 25 mm*, *Page: A4*. Descarga el PDF.
  - O el `pattern.png` de la documentación de OpenCV, que es el mismo patrón 9×6.
- **Al imprimir**: escala **100 % / tamaño real**, **sin** "ajustar a página". Después **mide una casilla con una regla**. Si no mide 25 mm, apunta lo que mida y pásalo con `--square-size`. Ese valor no cambia `K`, solo documenta la escala.
- **Montaje**: pégalo **totalmente plano** sobre algo rígido (cartón pluma, una carpeta rígida o una tabla). Un papel ondulado arruina la calibración. Mejor papel **mate**, para evitar reflejos.
- Deja el **margen blanco** alrededor del tablero; el detector lo necesita.

### 3. Graba el vídeo de calibración (30–60 s)

Con el tablero quieto sobre una mesa bien iluminada, mueve la cámara **despacio**:

1. Haz que el tablero aparezca en el **centro** y en las **cuatro esquinas** y los bordes de la imagen. La distorsión se mide sobre todo en los bordes.
2. **Inclina** la cámara unos 30–45° hacia cada lado (izquierda, derecha, arriba y abajo).
3. Varía la **distancia**: que el tablero ocupe entre ¼ y ¾ de la imagen.
4. El tablero debe verse **entero** siempre: todas las esquinas dentro de la imagen.
5. Evita la imagen movida: muévete despacio, con buena luz y sin contraluces ni reflejos sobre el papel.

Guárdalo en `data/` (está fuera de git), por ejemplo `data/calibration.mov`.

### 4. Ejecuta la calibración

```bash
uv run python scripts/calibrate_camera.py data/calibration.mov --debug-dir output/calibration_debug
# con fotos en vez de vídeo:
uv run python scripts/calibrate_camera.py data/calibration/
```

Opciones útiles:

- `--frames 40`: número de fotogramas del vídeo que se analizan.
- `--pattern 9x6`: esquinas interiores del tablero.
- `--square-size 25`: lado de la casilla en mm.
- `--output data/calibration.json`: dónde se guarda el resultado.

Ejemplo de salida:

```
  [ok]        frame_00123  (1920x1080)
  [descarta]  frame_00456  (1920x1080): tablero no encontrado
...
Fotos usadas:      34 de 40
Resolución:        1920x1080 px (usa ESTA misma en el vídeo)
Focales fx, fy:    1450.12, 1449.87 px
Punto principal:   958.40, 541.10 px
Campo de visión:   67.0 grados en horizontal
Distorsión D:      [ 0.12 -0.31  0.    0.    0.25]  (k1, k2, p1, p2, k3)
Error RMSE:        0.312 px -> EXCELENTE (< 0.5 px)

Calibración guardada en data/calibration.json
```

### 5. ¿Es buena la calibración?

- **RMSE < 0,5 px**: excelente. **< 1 px**: aceptable. **≥ 1 px**: repítela.
- **Al menos 10–15 vistas válidas.** Si se descartan muchas, revisa la luz, el desenfoque y que el tablero se vea entero.
- Mira `output/calibration_debug/`: cada imagen muestra las esquinas detectadas unidas por líneas de colores, que deben caer exactamente sobre las esquinas del tablero.
- El **punto principal** debe salir cerca del centro de la imagen (en 1080p, cerca de 960, 540).
- `fx` y `fy` deben ser casi iguales.

Si sale mal: tablero no plano, estabilización activada, enfoque no bloqueado o pocas vistas en las esquinas de la imagen.

---

## Tutorial: grabar el objeto

Con **los mismos ajustes** de la calibración (misma resolución, lente, enfoque y exposición, y la estabilización desactivada).

**El objeto**:

- Rígido y quieto, con **mucha textura**: dibujos, letras o superficies rugosas.
- Evita objetos brillantes, transparentes o de un solo color liso. El método se basa en encontrar puntos reconocibles en la superficie.
- Tamaño cómodo: de una taza a una caja de zapatos.

**El fondo y la luz**:

- Fondo **liso y de un color que contraste** con el objeto (una cartulina o una sábana lisa). La segmentación clásica separa el objeto del fondo por color.
- Luz difusa y uniforme, sin sombras duras ni reflejos.

**La grabación (vídeo orbital)**:

- **Mueve tú la cámara alrededor del objeto**. No gires el objeto ni uses una plataforma giratoria: el fondo quieto confundiría el cálculo de movimiento.
- Una vuelta completa (~360°) **lenta y continua**, de 30–60 s, a distancia y altura más o menos constantes.
- El objeto debe ocupar entre ⅓ y ½ de la imagen y estar siempre entero dentro.
- Guárdalo en `data/`, por ejemplo `data/object_orbit.mov`.

**Para la prueba de dos vistas (Ticket 5)**: extrae dos fotogramas de **ese mismo vídeo**, separados unos 10–20° de giro. No hagas fotos en modo *Foto*, porque tendrían otra `K`.

No hace falta dibujar máscaras a mano: la ingesta separa el objeto del fondo (siguiente tutorial).

Recuerda: `data/` y `output/` están fuera de git. Comprueba con `git status` que no aparece ningún vídeo ni ninguna imagen.

---

## Tutorial: comprobar la ingesta de tu vídeo

Antes de reconstruir, mira qué fotogramas y máscaras va a usar el pipeline:

```bash
uv run python scripts/ingest_video.py data/object_orbit.mov --hsv-bg 35,60,40:85,255,255
```

El script hace, en orden:

1. Lee 1 de cada `--stride` fotogramas (por defecto 5). Si la resolución no coincide con `data/calibration.json`, se detiene: graba en el mismo modo con el que calibraste.
2. Quita la distorsión de la lente. A partir de aquí la `K` es la calibrada y la distorsión vale cero.
3. Separa el objeto del fondo de una de estas dos formas:
   - `--hsv-bg h,s,v:h,s,v`: das el rango de color **del fondo** en HSV (H va de 0 a 179) y se considera objeto todo lo demás. Por ejemplo, una cartulina verde ≈ `35,60,40:85,255,255` y una azul ≈ `95,60,40:130,255,255`.
   - `--grabcut x,y,ancho,alto`: das una caja que contiene el objeto en **todos** los fotogramas.
   - Sin ninguna de las dos opciones se usa la imagen entera.
4. Descarta los fotogramas borrosos. El script imprime la nitidez de cada fotograma: si descarta demasiados, baja `--blur-threshold` (por defecto 100). El valor adecuado depende de la resolución y de la textura.
5. Conserva como fotogramas clave solo los que se han movido al menos `--min-flow` píxeles (por defecto 5) respecto al anterior. Avisa si el movimiento parece una rotación pura de la cámara, sin desplazamiento, porque esa vista no da profundidad.

En `output/ingest/` encontrarás cada fotograma clave y una versión con el fondo oscurecido. **Comprueba que el objeto está entero y que no sobra fondo**. Si no es así, ajusta el rango HSV o la caja.

## Tutorial: reconstruir tu vídeo

Cuando las máscaras se vean bien, usa **los mismos flags** con el script de reconstrucción:

```bash
uv run python scripts/reconstruct_video.py data/objeto_macbook.mov  --calibration data/calibration_macbook.json --hsv-bg 35,60,40:85,255,255 --view
```

Escribe `reconstruction.ply`, `reconstruction.npz` y `metadata.json` en `output/reconstruction/`. Si falla o registra pocas vistas, revisa esto (lo aprendimos con las escenas sintéticas, [ADR-0013](docs/adr/0013-pipeline-orchestrator-and-synthetic-clip.md)):

- **Textura**: un objeto liso o con manchas grandes da pocos puntos SIFT. Mejor uno con dibujo fino, letras o grano.
- **Tamaño en el encuadre**: si el objeto ocupa poco, la pose inicial puede salir mal (la cámara parece "avanzar" en lugar de girar alrededor). Acércate para que llene buena parte de la imagen.
- **Caras planas**: si las dos primeras vistas solo ven una cara plana, la geometría es degenerada. Empieza el vídeo con el objeto en una esquina, viendo 2 o 3 caras.

---

## Estado del proyecto

El plan completo y su estado está en el [issue #1 (MVP Spec)](https://github.com/dextbrawl/recon3d/issues/1) y en sus sub-issues.

**Hecho** (validado con tests sintéticos: 105 en verde):

| Módulo | Qué hace |
|---|---|
| `recon3d.calibrate` | Calibra la cámara con un tablero de ajedrez y guarda y lee `calibration.json` |
| `recon3d.sfm` | Generador de escenas sintéticas, geometría de dos vistas (MAGSAC++ + reajuste lineal, [ADR-0011](docs/adr/0011-robust-essential-matrix-magsac-plus-linear-refit.md)), triangulación y pose de vistas nuevas (PnP + RANSAC) |
| `recon3d.ingest` | Lee el vídeo, quita la distorsión, separa el objeto del fondo (HSV o GrabCut), descarta fotogramas borrosos y elige fotogramas clave por flujo óptico |
| `recon3d.sfm.matching` | SIFT restringido a la máscara, ratio test de Lowe y error claro (`InsufficientMatchesError`) si hay menos de 50 inliers |
| `recon3d.sfm.incremental` | Bucle multi-vista: registro de vistas nuevas con PnP y pistas de visibilidad ([ADR-0012](docs/adr/0012-point-tracks-observation-table.md)) |
| `recon3d.sfm.bundle_adjustment` | Bundle Adjustment global con jacobiano disperso y pérdida Huber |
| `recon3d.reconstruct` | Pipeline completo: fotogramas clave → nube exportada ([ADR-0013](docs/adr/0013-pipeline-orchestrator-and-synthetic-clip.md)) |
| `recon3d.ingest.synthetic_clip` | Imágenes sintéticas renderizadas por trazado de rayos, con ground truth |
| `recon3d.eval` | Alineación Sim(3) (Umeyama), ATE, error de rotación y distancia de Chamfer |
| `recon3d.filter` | Eliminación estadística de puntos 3D aislados |
| `recon3d.export` | PLY binario, `.npz`, `metadata.json` y acceso a los arrays en memoria |
| `scripts/` | `calibrate_camera.py`, `demo_synthetic.py` (y `--clip`), `ingest_video.py` y `reconstruct_video.py` |

**Pendiente**, en orden aproximado:

1. **Calibración y vídeo reales** (#3, lo haces tú). Desbloquea lo siguiente.
2. **Dos vistas con tus fotogramas reales** (#6) y **pipeline completo sobre tu vídeo** (#14, lo validas tú con `reconstruct_video.py`).

---

## Desarrollo

```bash
uv run pytest && uv run ruff check .     # verificación completa
uv run ruff format .                     # formatear
```

- Las decisiones de diseño están en [`docs/adr/`](docs/adr/) y el vocabulario en [`GLOSSARY.md`](GLOSSARY.md).
- Flujo de trabajo: grilling → spec → tickets (GitHub issues) → TDD → verificación → revisión.
- Rama de integración actual: `mvp/classical-sfm`.

## Licencia

[MIT](LICENSE) © 2026 Nicolas Sanchez Alvarez. Puedes usar, modificar y redistribuir el código libremente, también con fines comerciales, siempre que conserves el aviso de copyright y la licencia.
