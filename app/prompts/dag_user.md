<objetivo>
{goal}
</objetivo>

<historial_conversacion>
{prior_context}
</historial_conversacion>

<herramientas_disponibles>
{tools}
</herramientas_disponibles>

<tarea_a_evaluar>
{task}
</tarea_a_evaluar>

Planifica únicamente la tarea dentro de <tarea_a_evaluar> como un DAG de nodos atómicos según tus
instrucciones: apóyate en <historial_conversacion> solo como contexto de fondo si es relevante, en
<herramientas_disponibles> según el criterio de <herramientas_y_atomicidad>, y responde con el JSON de
nodos indicado, sin texto adicional.
