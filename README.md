Rendimiento académico de estudiantes

Proyecto de análisis y modelado sobre el rendimiento académico de 1000 estudiantes. 
Cubre:

Análisis exploratorio
Preprocesamiento
Entrenamiento y validación de un modelo de regresión (nota_final)
Entrenamiento y validación de un modelo de clasificación (aprobado)

El detalle completo del análisis, los resultados y las conclusiones está en informe_proyecto.md.

Estructura
Proyecto estudiante/
├── dataset_estudiantes.csv     # Datos de entrada
├── proyecto_estudiantes.py     # Script con todo el análisis
├── requirements.txt            # Dependencias
├── informe_proyecto.md         # Informe con resultados y conclusiones
├── README.md                   # Este archivo
└── figuras/                    # Gráficas generadas por el script

Los resultados (métricas, contrastes, importancias) se muestran por consola, y las gráficas se guardan como PNG en figuras/. La ejecución tarda entre 1 y 3 minutos por la búsqueda de hiperparámetros. El script usa semilla fija (42), por lo que los resultados son reproducibles.

Resumen de resultados

- Regresión: la regresión lineal obtiene el mejor resultado (R² = 0.39, MAE = 6.1 puntos en test). Los modelos de árboles no la mejoran, lo que indica una relación esencialmente lineal.
- Clasificación: regresión logística balanceada con umbral ajustado (ROC-AUC = 0.81, PR-AUC = 0.41). Detecta 6 de cada 10 suspensos, con una precisión baja (0.27) en esa clase.
- Variables clave: horas de estudio semanales, nota anterior y tasa de asistencia. El sueño, la edad y el horario de estudio no aportan capacidad predictiva.
- 
Figuras
Archivo	Contenido
01_distribuciones.png	Distribución de las variables numéricas
02_categoricas.png	Nota y % de aprobados por variable categórica
03_correlaciones.png	Matriz de correlación
04_dispersion.png	Relación de las principales variables con nota_final
05_regresion_diagnostico.png	Real vs predicho, residuos y QQ-plot
06_regresion_importancia.png	Importancia de variables (regresión)
07_clasificacion_evaluacion.png	Matriz de confusión, curva ROC y precisión-recall
08_clasificacion_importancia.png	Importancia de variables (clasificación)
