# Contrato de interoperabilidad y entrega de nube de puntos cruda

- **Estado**: Aceptada
- **Fecha de resolución**: 2026-11-18
- **Criterio rector**: Máxima interoperabilidad y estricta separación de responsabilidades.

## Decisión y alcance de la entrega

Decidimos que `recon3d` entregará exclusivamente la **reconstrucción 3D cruda** del objeto (sin fondo y con filtrado espacial de valores atípicos), sin densificar y sin reducir el número de puntos.

La reducción a 21 puntos clave, la asignación de escala métrica real, la densificación posterior y la conversión al sistema de coordenadas de navegación (ROS / drones) son responsabilidades exclusivas del sistema consumidor externo (David). Por tanto, `recon3d` no implementará lógica específica de ROS, drones ni muestreos semánticos arbitrarios.

## Especificación técnica del contrato

1. **Formatos de entrega**:
   - **Formato primario en disco**: Archivo **PLY binario** (`.ply` *little-endian*). Es el estándar universal más interoperable para nubes de puntos 3D (leído de forma nativa por Open3D, CloudCompare, MeshLab, Blender y herramientas de robótica como PCL). Contiene vértices con coordenadas `x, y, z` (`float32`), color opcional `red, green, blue` (`uint8` en rango 0-255) y campo escalar opcional de calidad `reprojection_error` (`float32`).
   - **Formato secundario en disco**: Archivo NumPy comprimido (`.npz`) con arrays planos `points: (N, 3)` (`float32`), `colors: (N, 3)` (`uint8`, opcional) y `errors: (N,)` (`float32`, opcional).
   - **Acceso en memoria (API Python)**: Función `export_to_arrays(result) -> tuple[np.ndarray, np.ndarray | None]` en el módulo `recon3d.export` que retorna directamente los arrays NumPy `(points, colors)` para integraciones en memoria sin I/O a disco.

2. **Sistema de coordenadas y convención de pose (inmutable)**:
   - **Marco de referencia del mundo**: Centrado de forma canónica en la pose del primer fotograma clave ($T_0 = [I \mid 0]$) siguiendo la convención estándar de visión por computador (OpenCV):
     - $+X$: hacia la derecha.
     - $+Y$: hacia abajo.
     - $+Z$: hacia adelante (profundidad en la dirección del eje óptico).
   - **Poses de cámara**: Convención Mundo a Cámara $T_{w \to c} = [R \mid t]$, con centros de cámara en el mundo $C = -R^T t$.
   - **Matriz de transformación a convención de cuerpo robótico (REP 103 / body frame)**:
     Para los sistemas que requieran coordenadas en convención de cuerpo (+X adelante, +Y izquierda, +Z arriba relativo a la orientación inicial de la cámara 0), se documenta la matriz de rotación ortogonal fija de conversión:
     $$X_{\text{body}} = R_{\text{vision} \to \text{body}} X_{\text{vision}}, \quad R_{\text{vision} \to \text{body}} = \begin{bmatrix} 0 & 0 & 1 \\ -1 & 0 & 0 \\ 0 & -1 & 0 \end{bmatrix}$$
     *Nota técnica*: Esta transformación define un marco de cuerpo (REP 103 `base_link`), no un marco geográfico de navegación ENU (*East-North-Up*). El eje +Z resultante («arriba») es estrictamente el eje -Y de la cámara 0; no coincide con la vertical de la gravedad física a menos que la cámara 0 estuviese perfectamente nivelada en la captura. `recon3d` no asume gravedad ni realiza nivelación inercial.

3. **Tratamiento y documentación de la escala**:
   - La nube se entrega en **escala relativa arbitraria** ($\|t_{0 \to 1}\| = 1.0$).
   - Se documenta explícitamente en el archivo de metadatos (`"scale": "arbitrary"`) y como comentario de cabecera en el fichero PLY (`comment scale: arbitrary (unit baseline)`), permitiendo al consumidor aplicar su propio factor métrico escalar si dispone de medidas físicas.

4. **Metadatos complementarios (`metadata.json`)**:
   - Junto a la nube se genera un archivo opcional `metadata.json` con información de calidad:
     - `point_count`: número de puntos 3D reconstruidos.
     - `scale`: `"arbitrary"`.
     - `coordinate_convention`: `"opencv_vision"` (`+X right, +Y down, +Z forward`).
     - `reprojection_error_rmse` y `reprojection_error_median`: residuos en píxeles.
     - `bounding_box`: límites espaciales `{"min": [x, y, z], "max": [x, y, z]}`.
     - `camera_count`: número de cámaras registradas con éxito.
     - `cameras`: lista de poses $\{[R_i \mid t_i]\}$ y centros ópticos $\{C_i\}$.

5. **Reversibilidad y aislamiento**:
   - Toda la serialización se encapsula en el módulo adaptador `recon3d.export`. La estructura del dominio `ReconstructionResult` permanece completamente ajena a los detalles de almacenamiento. Modificar formatos o añadir serializadores futuros se confina exclusivamente a este módulo.
