# 1. ¿Qué diferencia existe entre un perceptrón simple y un perceptrón multicapa?

En mi opinión, la principal diferencia es que el perceptrón simple solo puede resolver problemas lineales porque no cuenta con capas ocultas. En cambio, el perceptrón multicapa tiene una o más capas ocultas que le permiten aprender relaciones más complejas entre los datos, por lo que puede utilizarse para resolver problemas de clasificación mucho más difíciles, como el de predecir si un cliente aceptará una oferta bancaria.

# 2. ¿Qué función cumplen las capas ocultas?

Considero que las capas ocultas son las encargadas de aprender los patrones existentes en los datos. Gracias a ellas, la red neuronal puede combinar la información de diferentes variables y encontrar relaciones que no son evidentes, mejorando así la capacidad del modelo para realizar predicciones.

# 3. ¿Por qué fue necesario convertir variables categóricas a variables numéricas?

Fue necesario porque las redes neuronales trabajan únicamente con valores numéricos y no pueden procesar texto directamente. Por ese motivo se utilizó One-Hot Encoding para transformar las variables categóricas en variables numéricas sin perder la información que representan.

# 4. ¿Por qué se estandarizan las variables numéricas antes de entrenar una red neuronal?

Las variables numéricas se estandarizan para que todas tengan una escala similar y ninguna influya más que otra únicamente por tener valores más grandes. Esto permite que el entrenamiento sea más estable, que el algoritmo converja más rápido y que el modelo obtenga un mejor rendimiento.

# 5. ¿Qué significa hidden_layer_sizes=(16, 8)?

Significa que la red neuronal tiene dos capas ocultas. La primera está formada por 16 neuronas y la segunda por 8 neuronas. Esta arquitectura permite que el modelo aprenda diferentes niveles de complejidad durante el proceso de entrenamiento.

# 6. ¿Qué métrica considera más importante para este caso: accuracy, precision, recall o F1-score? Justifique.

Considero que la métrica más importante es el F1-score, ya que combina la precisión y el recall en una sola medida. En este caso el conjunto de datos está desbalanceado porque hay muchos más clientes que no aceptan la oferta que clientes que sí la aceptan. Por ello, basarse únicamente en el accuracy podría dar una impresión equivocada del rendimiento del modelo, mientras que el F1-score ofrece una evaluación más equilibrada.

# 7. ¿Qué riesgos existen si el banco usa este modelo para tomar decisiones comerciales reales?

Pienso que uno de los principales riesgos es que el modelo pueda equivocarse al clasificar clientes. Esto podría ocasionar que algunos clientes con alta probabilidad de aceptar la oferta no sean contactados o que el banco invierta recursos en clientes que realmente no están interesados. Además, si el modelo se utiliza sin supervisión ni actualizaciones periódicas, su desempeño puede disminuir con el tiempo debido a cambios en el comportamiento de los clientes.

# 8. ¿Por qué un modelo más grande no siempre es mejor?

Porque aumentar la cantidad de capas y neuronas no garantiza obtener mejores resultados. Un modelo demasiado grande puede tardar más en entrenar, consumir más recursos e incluso presentar sobreajuste, aprendiendo demasiado los datos de entrenamiento y perdiendo capacidad para predecir correctamente nuevos casos. Por ello, es importante buscar un equilibrio entre rendimiento, simplicidad y capacidad de generalización.

# Conclusión

Durante este laboratorio aprendí a implementar un Perceptrón Multicapa para resolver un problema real de clasificación utilizando el conjunto de datos Bank Marketing. Además de entrenar y evaluar el modelo mediante diferentes métricas, pude comparar distintas arquitecturas y comprobar que un modelo con mayor complejidad no siempre ofrece mejores resultados. También comprendí la importancia del preprocesamiento de los datos, especialmente la estandarización y la codificación de variables categóricas, para lograr un entrenamiento adecuado. Finalmente, concluí que la elección de un modelo no debe basarse únicamente en su precisión, sino también en su capacidad de generalizar, su eficiencia y los riesgos que implica utilizarlo en un entorno real.