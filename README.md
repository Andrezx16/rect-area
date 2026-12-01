# Medición de áreas rectangulares

### Sistema de Visión Artificial en Tiempo Real

Aplicación en Python que captura video desde una cámara cenital, identifica objetos rectangulares planos y calcula su área en centímetros cuadrados a partir de un patrón de dimensiones conocidas.

El programa usa OpenCV para filtrar la imagen, extraer bordes y detectar los lados y vértices de cada rectángulo.

## Funcionalidades

- **Captura en tiempo real:** adquiere video desde una cámara web o DroidCam.
- **Segmentación:** separa los objetos del fondo por contraste. Puede usar una imagen de la mesa vacía como referencia.
- **Filtrado y morfología:** aplica suavizado, apertura para eliminar manchas y cierre para rellenar grietas pequeñas.
- **Detección de rectángulos:** combina líneas de Hough con esquinas de Shi‑Tomasi refinadas a nivel subpíxel.
- **Calibración y medición:** usa un patrón de 10 × 10 cm para convertir el área de píxeles cuadrados a centímetros cuadrados.
- **Visualización y diagnóstico:** muestra los lados, los vértices, el área de cada objeto y los FPS. El diagnóstico permite revisar la máscara y los motivos de rechazo.

## Tecnologías utilizadas

- **Python:** lógica del programa, cálculo geométrico y calibración.
- **OpenCV:** captura de video, procesamiento de imágenes y visualización.
- **NumPy:** operaciones con imágenes y cálculos numéricos.

## Requisitos

- Python 3.12.
- Una cámara web disponible o DroidCam conectado.
- Las dependencias de `requirements.txt`.

## Instalación y ejecución

### 1. Clonar el repositorio

```bash
git clone URL_DEL_REPOSITORIO medicion-areas-github
cd medicion-areas-github
```

Reemplaza `URL_DEL_REPOSITORIO` por la dirección del repositorio en GitHub.

### 2. Crear un entorno virtual

```powershell
python -m venv .venv
```

Activa el entorno virtual en PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Instalar las dependencias

```powershell
python -m pip install -r requirements.txt
```

### 4. Ejecutar la aplicación

```powershell
python main.py
```

El programa abre la cámara de índice `0`. Si usas DroidCam, conéctalo antes de iniciar. Si aparece con otro índice, prueba con `python main.py 1` o cambia `1` por `2`.

**Primera medición.** Fija la cámara perpendicular a la superficie. Si la mesa tiene textura, puedes capturar el fondo vacío con `b`. Deja solo el patrón de **10 × 10 cm** y pulsa `c`. Cuando aparezca **Calibrado**, reemplaza el patrón por los objetos que quieras medir.

### Alternativa sin activar el entorno

Una vez creada la carpeta `.venv`, puedes usar su ejecutable de Python directamente para instalar las dependencias y arrancar la aplicación:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

## Controles de la aplicación

| Tecla | Función |
| --- | --- |
| `q` o `Esc` | Cerrar la aplicación. |
| `b` | Capturar el fondo vacío. |
| `r` | Borrar la referencia del fondo y volver a estimarlo a partir de la imagen en gris. |
| `c` | Calibrar con el patrón cuadrado de 10 × 10 cm. |
| `d` | Mostrar u ocultar el mapa de contraste, la máscara y los motivos de rechazo. |
| `+` o `-` | Aumentar o disminuir el umbral de segmentación. |

## Flujo de procesamiento

1. **Captura y calibración.** La cámara entrega los fotogramas. Con 20 muestras válidas del patrón, el programa calcula una escala en `cm/px` y la eleva al cuadrado para obtener el factor de área.
2. **Preprocesamiento.** Calcula el contraste del objeto con el fondo y suaviza la imagen con un filtro gaussiano de 5 × 5.
3. **Morfología y bordes.** Binariza la imagen y aplica primero apertura y luego cierre, con un elemento de 3 × 3 y tres iteraciones por operación. Aísla cada objeto y, cuando el contraste lo permite, expande su máscara local para recuperar partes de las esquinas antes de extraer los bordes con Canny.
4. **Geometría y área.** Detecta lados con Hough probabilístico y confirma sus intersecciones con esquinas de Shi‑Tomasi refinadas con `cornerSubPix`. Valida la forma rectangular, calcula el ancho y el alto a partir de los vértices y convierte su producto a `cm²` con la calibración.
5. **Visualización.** Dibuja los bordes y lados en verde, los vértices en rojo y muestra el área de cada objeto junto con los FPS.

## Estructura del proyecto

```text
medicion-areas-github/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Alcance y limitaciones

El sistema está pensado para objetos rectangulares planos y completamente visibles en el encuadre. La detección depende del contraste, la iluminación y el ángulo de la cámara. Un fondo mate y una luz uniforme facilitan la segmentación.

La aplicación muestra el área en `px²` hasta que dispone de una calibración válida. El programa guarda los factores y su configuración en un único registro local, `calibracion.json`. Si cambias la altura, el zoom o la posición de la cámara, repite la calibración con el patrón en el mismo plano que los objetos.

## Objetivo académico

Integrar técnicas de procesamiento digital de imágenes con OpenCV para detectar rectángulos, medir su área en tiempo real y comparar las lecturas con mediciones físicas de referencia.
