# Arquitectura modular profunda y desacoplamiento de carriles

Decidimos estructurar el sistema en 5 módulos profundos (`ingest`, `sfm`, `filter`, `export`, `eval`), descartando la creación de abstracciones preliminares entre carriles (clásico vs aprendido).

Los métodos de reconstrucción feed-forward aprendidos (DUSt3R/MASt3R) no operan por etapas canónicas de visión computacional clásica (features, epipolar, PnP, triangulación); por tanto, introducir jerarquías abstractas de "reconstructor" o interfaces comunes a nivel de paso algorítmico constituiría una abstracción especulativa y superficial (*shallow module*).

En su lugar, cada módulo expone una interfaz mínima y compacta:
- `ingest`: Vídeo y calibración $\to$ Secuencia de `Keyframe` desdistorsionados con máscaras 2D.
- `sfm`: Secuencia de `Keyframe` $\to$ `ReconstructionResult` inmutable (poses $T_{w \to c}$ y puntos 3D).
- `filter`: Limpieza estadística 3D de valores atípicos (*Statistical Outlier Removal*).
- `export`: Serialización a disco (PLY binario y `metadata.json`).
- `eval`: Comparación métrica de poses y nubes frente a *Ground Truth* o COLMAP mediante alineación Sim(3) (Umeyama).
