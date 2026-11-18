# Métricas de evaluación intrínseca y comparación con COLMAP vía Sim(3)

Decidimos establecer un conjunto canónico de métricas objetivas para validar el pipeline de reconstrucción y permitir su comparación directa contra COLMAP o secuencias sintéticas con *ground truth*:

1. **Métricas intrínsecas**: Se adopta el error de reproyección (RMSE global $< 1.5$ píxeles y mediana $< 1.0$ píxel) junto con la tasa de registro de cámaras ($> 85\%$) y la longitud media de pistas de visibilidad ($\ge 3$ vistas por punto).
2. **Comparación extrínseca**: Al existir ambigüedad global monocular de rotación, traslación y escala (*gauge freedom*), se establece como requisito previo e ineludible la alineación de similitud Sim(3) de 7 DoF mediante el algoritmo de Umeyama sobre las posiciones de los centros ópticos de cámara ($C_i = -R_i^T t_i$).
3. **Métricas de referencia**: Tras la alineación Sim(3), la fidelidad de la trayectoria se evalúa con el Error Absoluto de Trayectoria (ATE) y el error angular de rotación geodésica. La coherencia geométrica de la nube de puntos se evalúa mediante la Distancia de Chamfer simétrica, garantizando comparaciones justas independientemente de diferencias de densidad entre métodos.
