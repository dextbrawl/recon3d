# recon3d

[![CI](https://github.com/dextbrawl/recon3d/actions/workflows/ci.yml/badge.svg)](https://github.com/dextbrawl/recon3d/actions/workflows/ci.yml)
[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

```text
       .  *  .
     .- [ objeto ] -.
   /  3D <- 2D  <-   \
  '-------------------'
        ☐ PLY / NPZ
```

Reconstrucción 3D monocular de un objeto a partir de vídeo. El programa calcula una **nube de puntos 3D** del objeto, sin el fondo, y la exporta a PLY, NPZ y `metadata.json`.

Usa visión clásica: Structure from Motion con OpenCV, SciPy y NumPy, sin redes neuronales. Es un proyecto de aprendizaje, así que el código prioriza la claridad, y cada decisión de diseño está documentada en un [ADR](docs/adr/).

Proyecto de aprendizaje creado por Nicolás Sánchez Álvarez, inspirado y creado para el trabajo de David Sánchez.

- [Cómo funciona](#cómo-funciona)
- [Resultados con vídeo real](#resultados-con-vídeo-real)
- [Instalación](#instalación)
- [Probar lo que ya funciona (demo sintética)](#probar-lo-que-ya-funciona-demo-sintética)
- [Tutorial: calibrar la cámara](#tutorial-calibrar-la-cámara)
- [Tutorial: grabar el objeto](#tutorial-grabar-el-objeto)
- [Tutorial: comprobar la ingesta de tu vídeo](#tutorial-comprobar-la-ingesta-de-tu-vídeo)
- [Tutorial: reconstruir tu vídeo](#tutorial-reconstruir-tu-vídeo)
- [Limitaciones conocidas](#limitaciones-conocidas)
- [Estructura del código](#estructura-del-código)
- [Desarrollo](#desarrollo)

---

## Cómo funciona

```mermaid
flowchart LR
    V["Vídeo + calibración"] --> I["Ingesta<br/>desdistorsión, máscara,<br/>nitidez, fotogramas clave"]
    I --> F["SIFT en la máscara<br/>+ ratio test"]
    F --> P["Par inicial<br/>MAGSAC++ → E → pose"]
    P --> R["Registro incremental<br/>PnP + triangulación<br/>(ventana de 5 vistas)"]
    R --> B["Bundle Adjustment<br/>global (Huber)"]
    B --> O["Filtro de outliers"]
    O --> E["PLY / NPZ /<br/>metadata.json"]
```

1. **Ingesta**: se quita la distorsión de la lente con la calibración, se separa el objeto del fondo (por color HSV o GrabCut), se descartan los fotogramas borrosos y se eligen fotogramas clave por flujo óptico. Nitidez y flujo se miden **dentro de la máscara**, así que funciona tanto moviendo la cámara como con el objeto en un plato giratorio ([ADR-0010](docs/adr/0010-risks-capture-assumptions-and-mitigations.md)).
2. **Par inicial**: se busca, entre las 10 primeras vistas, una pareja para la vista 0 con línea base suficiente y que no sea un plano ni una rotación pura ([ADR-0016](docs/adr/0016-initial-pair-selection.md)). Su pose sale de la matriz esencial estimada con MAGSAC++ ([ADR-0014](docs/adr/0014-essential-matrix-without-linear-refit.md)).
3. **Registro incremental**: cada vista nueva se sitúa con PnP + RANSAC contra los puntos 3D de las 5 vistas registradas más cercanas en el tiempo, y añade puntos nuevos por triangulación ([ADR-0015](docs/adr/0015-registration-window-and-track-merging.md)).
4. **Bundle Adjustment**: refina a la vez todas las cámaras y puntos minimizando el error de reproyección, con jacobiano disperso y pérdida robusta de Huber ([ADR-0017](docs/adr/0017-bundle-adjustment-stopping-criterion.md)).
5. **Filtro y exportación**: se quitan los puntos aislados y se escriben la nube y los metadatos.

Convenciones: pose mundo→cámara $X_c = R X_w + t$, escala relativa con la primera línea base $\|t_{0 \to 1}\| = 1$ ([ADR-0005](docs/adr/0005-geometric-conventions.md)).

---

## Resultados con vídeo real

Un libro sobre un plato giratorio delante de un fondo verde, grabado con la webcam de un MacBook (1280×720). Medido con `scripts/benchmark_videos.py`:

| Vídeo | Fotogramas clave | Vistas registradas | Puntos | Error de reproyección (RMSE) | Giro reconstruido | Tiempo |
|---|---|---|---|---|---|---|
| libro2 | 93 | 59 (63 %) | 12 382 | 0,34 px | 236° | 40 s |
| libro3 | 77 | 34 (44 %) | 4 858 | 0,31 px | 145° | 13 s |

Lo que se registra queda muy bien ajustado (error por debajo de medio píxel), pero aún no se reconstruye la vuelta completa: ver [limitaciones conocidas](#limitaciones-conocidas).

Con escenas sintéticas, donde se conoce la verdad, los tests comprueban invariantes geométricos (restricción epipolar, quiralidad, ortonormalidad de $R$, error de reproyección) y, tras alinear con Sim(3), el error de trayectoria (ATE) y de rotación ([ADR-0008](docs/adr/0008-testing-strategy-synthetic-invariants.md)).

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

- Rígido (que no se deforme), con **mucha textura** por todas sus caras: dibujos, letras o superficies rugosas.
- Evita objetos brillantes, transparentes o de un solo color liso. El método se basa en encontrar puntos reconocibles en la superficie.
- Tamaño cómodo: de una taza a una caja de zapatos.

**El fondo y la luz**:

- Fondo **liso y de un color que contraste** con el objeto (una cartulina o una sábana lisa). La segmentación clásica separa el objeto del fondo por color.
- Luz difusa y uniforme, sin sombras duras ni reflejos.

**La grabación**, de una de estas dos formas:

- **Cámara alrededor del objeto**: una vuelta completa (~360°) **lenta y continua**, de 30–60 s, a distancia y altura más o menos constantes.
- **Cámara quieta y objeto en un plato giratorio**: funciona porque el fondo liso queda fuera de la máscara y no aporta puntos. El plato debe girar **despacio** (una vuelta en 30–60 s) y el fondo tiene que ser uniforme.

En los dos casos:

- El objeto debe ocupar entre ⅓ y ½ de la imagen y estar siempre entero dentro.
- Guárdalo en `data/`, por ejemplo `data/object_orbit.mov`.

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
4. Descarta los fotogramas borrosos, midiendo la nitidez **solo dentro de la máscara**, y los fotogramas en los que el objeto ocupa menos del 1 % de la imagen. El script imprime la nitidez de cada fotograma: si descarta demasiados, baja `--blur-threshold` (por defecto 100). El valor adecuado depende de la resolución y de la textura.
5. Conserva como fotogramas clave solo los que se han movido al menos `--min-flow` píxeles (por defecto 5) respecto al anterior, midiendo el flujo óptico del objeto. Avisa si el movimiento parece una rotación pura, sin desplazamiento, porque esa vista no da profundidad.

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

## Limitaciones conocidas

- **La cadena se corta**: si varias vistas seguidas ven poca textura (por ejemplo, el canto blanco de un libro), PnP no encuentra suficientes correspondencias 2D-3D y el resto del vídeo no se registra. Una grabación más lenta y un objeto con textura por todas partes ayudan mucho.
- **Deriva en 360°**: sin cierre de bucle, el error se acumula a lo largo de la vuelta y el final no encaja exactamente con el principio (se ve como superficies duplicadas desde arriba). Ver [#27](https://github.com/dextbrawl/recon3d/issues/27).
- **Escala relativa**: la nube no está en metros. Se puede escalar con un factor global si se mide algo del objeto.
- **Segmentación clásica**: separar por color exige un fondo liso que contraste. La segmentación aprendida (SAM) y los modelos feed-forward (DUSt3R, MASt3R, VGGT) son el segundo carril del proyecto ([#20](https://github.com/dextbrawl/recon3d/issues/20)).

---

## Estructura del código

| Módulo | Qué hace |
|---|---|
| `recon3d.calibrate` | Calibra la cámara con un tablero de ajedrez y guarda y lee `calibration.json` |
| `recon3d.ingest` | Lee el vídeo, quita la distorsión, separa el objeto del fondo (HSV o GrabCut), descarta fotogramas borrosos y elige fotogramas clave por flujo óptico |
| `recon3d.sfm.matching` | SIFT restringido a la máscara, ratio test de Lowe y error claro (`InsufficientMatchesError`) si hay menos de 50 inliers |
| `recon3d.sfm.two_view` | Matriz esencial con MAGSAC++, desambiguación por quiralidad y triangulación |
| `recon3d.sfm.pnp` | Pose de una vista nueva con PnP + RANSAC y refinamiento LM |
| `recon3d.sfm.incremental` | Par inicial, registro con ventana y pistas de visibilidad ([ADR-0012](docs/adr/0012-point-tracks-observation-table.md)) |
| `recon3d.sfm.bundle_adjustment` | Bundle Adjustment global con jacobiano disperso y pérdida Huber |
| `recon3d.reconstruct` | Pipeline completo: fotogramas clave → nube exportada ([ADR-0013](docs/adr/0013-pipeline-orchestrator-and-synthetic-clip.md)) |
| `recon3d.filter` | Eliminación estadística de puntos 3D aislados |
| `recon3d.export` | PLY binario, `.npz`, `metadata.json` y acceso a los arrays en memoria |
| `recon3d.eval` | Alineación Sim(3) (Umeyama), ATE, error de rotación y distancia de Chamfer |
| `recon3d.benchmark` | Resume cada ejecución en una fila de la tabla de métricas |
| `recon3d.ingest.synthetic_clip` | Imágenes sintéticas renderizadas por trazado de rayos, con ground truth |
| `scripts/` | `calibrate_camera.py`, `demo_synthetic.py`, `ingest_video.py`, `reconstruct_video.py` y `benchmark_videos.py` |

---

## Desarrollo

```bash
uv run pytest && uv run ruff check .     # verificación completa (la misma que ejecuta el CI)
uv run ruff format .                     # formatear
```

- Las decisiones de diseño están en [`docs/adr/`](docs/adr/) y el vocabulario en [`GLOSSARY.md`](GLOSSARY.md).
- Flujo de trabajo: grilling → spec → tickets (GitHub issues) → TDD → verificación → revisión.
- Vídeos, imágenes y nubes de puntos se quedan fuera de git (`data/` y `output/`).

---

## Licencia

[MIT](LICENSE) © 2026 Nicolas Sanchez Alvarez. Puedes usar, modificar y redistribuir el código libremente, también con fines comerciales, siempre que conserves el aviso de copyright y la licencia.
