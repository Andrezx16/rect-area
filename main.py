#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
 PROYECTO FINAL - VISIÓN ARTIFICIAL
 Universidad de Nariño (Sede Ipiales) - Ingeniería de Sistemas
 Medición en tiempo real del área (cm^2) de objetos rectangulares planos
 con una cámara cenital fija (DroidCam como cámara virtual de Windows).
==============================================================================

ETAPAS DEL PROCESAMIENTO
  Etapa 1  Captura cenital y calibración con el patrón de 10x10 cm.
  Etapa 2  Cálculo del contraste con el fondo y suavizado gaussiano 5x5.
  Etapa 3  Binarización, apertura, cierre y detección de bordes por objeto.
  Etapa 4  Detección de lados y esquinas, validación y cálculo del área.
  Etapa 5  Dibujo de bordes, lados y vértices. La barra superior muestra
           los FPS y el área en px^2 o cm^2, según la calibración.

TECLAS
  b  capturar el fondo vacío (piso sin objetos)
  c  calibrar con el patrón de 10x10 cm (único objeto en escena)
  +  / -  subir / bajar el umbral de segmentación
  d  ventana de depuración (mapa de diferencia y máscara)
  r  borrar el fondo capturado
  q / ESC  salir

USO
  python main.py          (usa INDICE_CAMARA)
  python main.py 1        (fuerza el índice 1)

Requisitos: Python 3.12 y las dependencias de requirements.txt.
"""

import os
import sys
import json
import time
import math
import tempfile

import cv2
import numpy as np


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================
INDICE_CAMARA = 0              # Cambiar a 1 o 2 si Windows asigna DroidCam a otro índice
ANCHO_CAPTURA = 640
ALTO_CAPTURA = 480

LADO_REAL_CONOCIDO_CM = 10.0   # Lado del patrón cuadrado, en cm
ARCHIVO_CALIBRACION = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "calibracion.json")

# --- Segmentación ---
UMBRAL_DIFERENCIA = 35         # Nivel en D para considerar "objeto" (ajustable con +/-)
TAM_MORF = 3                   # Tamaño del elemento estructurante (cuadrado de unos)
ITER_MORF = 3                  # Iteraciones por operación morfológica
AREA_MIN_PX = 1500             # Objetos más pequeños se descartan como ruido
AREA_MAX_FRAC = 0.6            # Regiones > 60 % de la imagen = cambio de iluminación
MAX_OBJETOS = 8                # Límite de objetos por frame (protege los FPS)
MARGEN_ROI = 10                # Margen (px) alrededor de cada objeto aislado
FRAMES_FONDO = 15              # Frames promediados al capturar el fondo
FRAMES_CALIBRACION = 20        # Muestras (mediana) para calibrar

# --- HoughLinesP ---
N_LINEAS = 4                   # Grupos de segmentos para los lados del rectángulo
HOUGHP_UMBRAL = 30
HOUGHP_MAX_GAP = 10
TOL_ANG_GRUPO = np.deg2rad(10) # Segmentos con ángulo y distancia similares = misma recta
TOL_DIST_GRUPO = 8.0

# --- Refinamiento subpíxel de las rectas (mínimos cuadrados totales) ---
TOL_AJUSTE = 2.0               # Distancia (px) para decidir si un borde pertenece a una recta

# --- Esquinas ---
RADIO_FUSION = 12.0            # Distancia máxima entre una esquina y una intersección, en px
PESO_ESQUINA = 0.3             # Vértice = 0.7 * intersección Hough + 0.3 * esquina

# --- Validación geométrica ---
TOL_ORTOGONAL = np.deg2rad(15) # Tolerancia de paralelismo / perpendicularidad
TOL_ANGULO_VERTICE = np.deg2rad(5)
TOL_LADOS_OPUESTOS = 0.08
TOL_RELACION_AREA = 0.15       # |área polígono / área máscara - 1| máximo

VENTANA = "Medicion de areas - Vision Artificial UDENAR"
ANCHO_VENTANA = 900
ALTO_VENTANA = 720
VERDE = (0, 255, 0)
ROJO = (0, 0, 255)
AMARILLO = (0, 255, 255)
BLANCO = (255, 255, 255)
NEGRO = (0, 0, 0)


# ==============================================================================
# ETAPA 2: PREPROCESAMIENTO
# ==============================================================================
def a_gris(frame):
    """Convierte un fotograma BGR a escala de grises en float32."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)


def mapa_diferencia(frame, gris, fondo):
    """Calcula una señal de contraste con un valor por píxel.

    Con fondo capturado se toma la mayor diferencia absoluta entre los
    canales BGR. Sin fondo se usa la diferencia con la mediana del gris.
    """
    if fondo is not None:
        return cv2.absdiff(frame, fondo).max(axis=2).astype(np.float32)
    piso = float(np.median(gris[::4, ::4]))
    return np.abs(gris - piso).astype(np.float32)


def suavizar(img):
    """Reduce el ruido con un filtro gaussiano de 5x5."""
    return cv2.GaussianBlur(img, (5, 5), 0)


def binarizar(D, umbral):
    """Máscara binaria 0/1 (1 = objeto)."""
    _, b = cv2.threshold(D, umbral, 1, cv2.THRESH_BINARY)
    return b.astype(np.uint8)


# ==============================================================================
# ETAPA 3: MORFOLOGÍA Y BORDES
# ==============================================================================
def morfologia(mask, k=TAM_MORF, iteraciones=ITER_MORF):
    """Elimina manchas con apertura y rellena grietas con cierre."""
    ee = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    abierta = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ee, iterations=iteraciones)
    return cv2.morphologyEx(abierta, cv2.MORPH_CLOSE, ee, iterations=iteraciones)


def detectar_bordes(region):
    """Extrae los bordes de una región binaria con Canny."""
    return (cv2.Canny(region * 255, 50, 150) > 0).astype(np.uint8)


# ==============================================================================
# ETAPA 4a: TRANSFORMADA DE HOUGH
# Las rectas se devuelven en coordenadas GLOBALES con la forma normal
#   x*cos(teta) + y*sin(teta) = rho,   teta en [0, pi)
# ==============================================================================
def hough_opencv(bordes, x0, y0, lado_min):
    """HoughLinesP + agrupación de segmentos colineales en 4 rectas."""
    # Un lado corto necesita un mínimo de votos menor que uno largo.
    min_long = max(8, int(0.3 * lado_min))
    votos = max(8, min(HOUGHP_UMBRAL, lado_min // 2))
    segs = cv2.HoughLinesP(bordes * 255, 1, np.pi / 360, votos,
                           minLineLength=min_long, maxLineGap=HOUGHP_MAX_GAP)
    if segs is None:
        return []
    segs = np.asarray(segs, dtype=np.float64).reshape(-1, 4)
    longs = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    grupos = []                                     # [rho, teta, longitud acumulada]
    for idx in np.argsort(-longs):
        x1, y1, x2, y2 = segs[idx]
        t = (math.atan2(y2 - y1, x2 - x1) + np.pi / 2) % np.pi
        r = x1 * math.cos(t) + y1 * math.sin(t)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        for g in grupos:
            if (dif_angular(t, g[1]) < TOL_ANG_GRUPO and
                    abs(mx * math.cos(g[1]) + my * math.sin(g[1]) - g[0]) < TOL_DIST_GRUPO):
                g[2] += longs[idx]
                break
        else:
            grupos.append([r, t, longs[idx]])
    grupos.sort(key=lambda g: -g[2])
    return [(r + x0 * math.cos(t) + y0 * math.sin(t), t) for r, t, _ in grupos[:N_LINEAS]]


# ==============================================================================
# ETAPA 4: INTERSECCIONES Y VALIDACIÓN DEL RECTÁNGULO
# ==============================================================================
def dif_angular(a, b):
    """Diferencia entre dos direcciones de recta (módulo pi)."""
    d = abs(a - b) % np.pi
    return min(d, np.pi - d)


def separacion(l1, l2):
    """Distancia entre dos rectas casi paralelas (considera teta ~ 0 vs ~ pi)."""
    (r1, t1), (r2, t2) = l1, l2
    return abs(r1 - r2) if abs(t1 - t2) <= np.pi / 2 else abs(r1 + r2)


def interseccion(l1, l2):
    """Punto de corte de dos rectas en forma normal (sistema 2x2)."""
    (r1, t1), (r2, t2) = l1, l2
    det = math.sin(t2 - t1)
    if abs(det) < 1e-6:
        return None
    x = (r1 * math.sin(t2) - r2 * math.sin(t1)) / det
    y = (r2 * math.cos(t1) - r1 * math.cos(t2)) / det
    return (x, y)


def refinar_linea(rho, teta, pts, tol=TOL_AJUSTE):
    """Refina la recta por mínimos cuadrados con los puntos de borde cercanos."""
    for _ in range(2):
        n = np.array([math.cos(teta), math.sin(teta)])
        sel = pts[np.abs(pts @ n - rho) <= tol]
        if len(sel) < 10:
            break
        m = sel.mean(axis=0)
        _, vec = np.linalg.eigh(np.cov((sel - m).T))
        nn = vec[:, 0]                              # normal = autovector menor
        if nn @ n < 0:
            nn = -nn
        teta, rho = math.atan2(nn[1], nn[0]), float(m @ nn)
        if teta < 0:
            teta, rho = teta + np.pi, -rho
        if teta >= np.pi:
            teta, rho = teta - np.pi, -rho
    return rho, teta


def formar_rectangulo(lineas):
    """Agrupa 4 rectas en dos familias paralelas, verifica que sean
    perpendiculares y devuelve los 4 vértices en orden cíclico."""
    if len(lineas) < 4:
        return None, None
    l = lineas[:4]
    particiones = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    (a, b), (c, d) = min(particiones, key=lambda p: dif_angular(l[p[0][0]][1], l[p[0][1]][1]) +
                         dif_angular(l[p[1][0]][1], l[p[1][1]][1]))
    A0, A1, B0, B1 = l[a], l[b], l[c], l[d]
    if dif_angular(A0[1], A1[1]) > TOL_ORTOGONAL or dif_angular(B0[1], B1[1]) > TOL_ORTOGONAL:
        return None, None                           # lados opuestos no paralelos
    if abs(dif_angular(A0[1], B0[1]) - np.pi / 2) > TOL_ORTOGONAL:
        return None, None                           # familias no perpendiculares
    if separacion(A0, A1) < 5 or separacion(B0, B1) < 5:
        return None, None                           # recta duplicada
    vs = [interseccion(A0, B0), interseccion(A0, B1), interseccion(A1, B1), interseccion(A1, B0)]
    if any(p is None for p in vs):
        return None, None
    return np.array(vs, dtype=np.float64), [A0, B1, A1, B0]


def fusionar_vertices(vertices, esquinas):
    """Asocia cada intersección de Hough con una esquina distinta de su vecindad."""
    if vertices is None or len(esquinas) < 4:
        return None

    distancias = np.linalg.norm(vertices[:, None] - esquinas[None, :], axis=2)
    vecinos = [
        [j for j in np.argsort(fila) if fila[j] <= RADIO_FUSION]
        for fila in distancias
    ]
    asignadas = {}

    def asignar(vertice, vistas):
        # Si una esquina ya está ocupada, intenta mover su vértice a otra.
        for esquina in vecinos[vertice]:
            if esquina in vistas:
                continue
            vistas.add(esquina)
            previo = asignadas.get(esquina)
            if previo is None or asignar(previo, vistas):
                asignadas[esquina] = vertice
                return True
        return False

    for vertice in sorted(range(4), key=lambda i: len(vecinos[i])):
        if not asignar(vertice, set()):
            return None
    orden = np.empty(4, dtype=int)
    for esquina, vertice in asignadas.items():
        orden[vertice] = esquina
    return (1 - PESO_ESQUINA) * vertices + PESO_ESQUINA * esquinas[orden]


def es_rectangulo(vertices):
    vectores = np.roll(vertices, -1, axis=0) - vertices
    lados = np.linalg.norm(vectores, axis=1)
    if not np.all(np.isfinite(lados)) or np.any(lados <= 0):
        return False
    unitarios = vectores / lados[:, None]
    cosenos = np.sum(unitarios * np.roll(unitarios, -1, axis=0), axis=1)
    return (
        cv2.isContourConvex(vertices.astype(np.float32).reshape(-1, 1, 2))
        and np.max(np.abs(cosenos)) <= math.sin(TOL_ANGULO_VERTICE)
        and np.all(np.abs(lados[:2] - lados[2:])
                   <= TOL_LADOS_OPUESTOS * np.maximum(lados[:2], lados[2:]))
    )


# ==============================================================================
# ETAPA 4b: DETECCIÓN DE ESQUINAS (coordenadas de la ROI)
# ==============================================================================
def esquinas_opencv(img):
    """Shi-Tomasi (goodFeaturesToTrack) + refinamiento subpíxel (cornerSubPix)."""
    g = cv2.GaussianBlur(img.astype(np.uint8), (5, 5), 0)
    p = cv2.goodFeaturesToTrack(g, maxCorners=8, qualityLevel=0.1, minDistance=10, blockSize=5)
    if p is None:
        return np.empty((0, 2))
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    p = cv2.cornerSubPix(g, p.astype(np.float32), (5, 5), (-1, -1), criterio)
    return p.reshape(-1, 2).astype(np.float64)


# ==============================================================================
# ESTADO DE LA MEDICIÓN Y PROCESAMIENTO POR FOTOGRAMA
# ==============================================================================
class MedidorAreas:
    def __init__(self):
        self.umbral = UMBRAL_DIFERENCIA
        self.fondo = None
        self._acum_fondo = None
        self._frames_fondo = 0
        self.calibrando = False
        self._muestras_calib = []
        self._frames_calib = 0
        self._captura = None
        self._contexto_muestras = None
        self.calibracion = self._cargar_calibracion()
        self._mensaje, self._t_mensaje = "", 0.0

    # Mensajes de la interfaz
    def avisar(self, texto, dur=3.0):
        print(texto)
        self._mensaje, self._t_mensaje = texto, time.time() + dur

    # Etapa 1: calibración
    def configurar_captura(self, indice, forma):
        """Registra cámara y resolución real antes de redimensionar."""
        captura = (indice, *forma[:2])
        if self._captura is not None and self._captura != captura:
            self.borrar_fondo()
        self._captura = captura

    def _cargar_calibracion(self):
        try:
            with open(ARCHIVO_CALIBRACION, encoding="utf-8") as archivo:
                datos = json.load(archivo)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as error:
            print(f"No se pudo cargar la calibracion: {error}")
            return {}
        if not isinstance(datos, dict):
            return {}
        # Recupera la calibración OpenCV de los archivos anteriores.
        registro = datos if "contexto" in datos else datos.get("opencv")
        contexto = registro.get("contexto") if isinstance(registro, dict) else None
        if not isinstance(contexto, dict):
            return {}
        contexto.pop("distancia_cm", None)
        return registro

    def _contexto_calibracion(self):
        if self._captura is None:
            return None
        return {
            "captura": list(self._captura),
            "ancho_proceso": ANCHO_CAPTURA,
            "umbral": self.umbral,
            "con_fondo": self.fondo is not None,
            "lado_patron_cm": LADO_REAL_CONOCIDO_CM,
        }

    def factor(self):
        """Devuelve la escala si coincide con la configuración actual."""
        contexto = self._contexto_calibracion()
        datos = self.calibracion
        if self.calibrando or self._frames_fondo or contexto is None:
            return None
        if datos.get("contexto") != contexto:
            return None
        escala = datos.get("factor_escala_cm_px")
        area = datos.get("factor_area_cm2_px2")
        if not all(type(v) in (int, float) and 0 < v < math.inf for v in (escala, area)):
            return None
        return datos if math.isclose(escala, math.sqrt(area)) else None

    def iniciar_calibracion(self):
        contexto = self._contexto_calibracion()
        if contexto is None or self._frames_fondo > 0:
            self.avisar("Espere a que haya video y termine la captura de fondo")
            return
        self._contexto_muestras = contexto
        self.calibrando, self._muestras_calib, self._frames_calib = True, [], 0
        lado = LADO_REAL_CONOCIDO_CM
        self.avisar(f"Calibrando: deje SOLO el patron de {lado:.0f}x{lado:.0f} cm...", 5)

    def paso_calibracion(self, objetos):
        """Usa la mediana del lado del patrón para calcular cm/px y cm^2/px^2."""
        if not self.calibrando:
            return
        contexto = self._contexto_calibracion()
        if self._frames_fondo or contexto != self._contexto_muestras:
            self.calibrando = False
            self.avisar("Cambio de configuracion. Inicie otra calibracion.")
            return
        self._frames_calib += 1
        validos = [objeto for objeto in objetos if objeto["valido"]]
        if len(validos) == 1:
            lados = validos[0]["lados"]
            if 0 < min(lados) and max(lados) / min(lados) < 1.10:
                self._muestras_calib.append(float(np.mean(lados)))
        if len(self._muestras_calib) >= FRAMES_CALIBRACION:
            lado_medido_px = float(np.median(self._muestras_calib))
            factor_escala = LADO_REAL_CONOCIDO_CM / lado_medido_px
            factor_area = factor_escala * factor_escala
            self.calibracion = {
                "contexto": contexto,
                "factor_escala_cm_px": factor_escala,
                "factor_area_cm2_px2": factor_area,
                "lado_patron_px": lado_medido_px,
                "fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            self.calibrando = False
            if self._guardar_calibracion():
                self.avisar(f"Calibrado: lado={lado_medido_px:.2f} px  "
                            f"escala={factor_escala:.5f} cm/px", 6)
            else:
                self.avisar("Calibrado para esta sesion. No se pudo guardar el archivo.", 6)
        elif self._frames_calib > 5 * FRAMES_CALIBRACION:
            self.calibrando = False
            self.avisar(f"Calibracion incompleta: {len(self._muestras_calib)}/{FRAMES_CALIBRACION} "
                        "muestras del patron", 5)

    def _guardar_calibracion(self):
        temporal = None
        try:
            carpeta = os.path.dirname(os.path.abspath(ARCHIVO_CALIBRACION))
            with tempfile.NamedTemporaryFile(
                dir=carpeta, suffix=".tmp", mode="w", encoding="utf-8", delete=False
            ) as archivo:
                temporal = archivo.name
                json.dump(self.calibracion, archivo, indent=2)
            os.replace(temporal, ARCHIVO_CALIBRACION)
        except OSError as error:
            if temporal is not None:
                try:
                    os.unlink(temporal)
                except OSError:
                    pass
            print(f"No se pudo guardar la calibracion: {error}")
            return False
        return True

    # Referencia opcional del fondo
    def iniciar_fondo(self):
        self._acum_fondo, self._frames_fondo = None, FRAMES_FONDO
        self.avisar("Capturando fondo: retire todos los objetos...", 3)

    def borrar_fondo(self):
        self.fondo, self._acum_fondo, self._frames_fondo = None, None, 0

    def paso_fondo(self, frame):
        if self._frames_fondo <= 0:
            return
        f = frame.astype(np.float32)
        self._acum_fondo = f if self._acum_fondo is None else self._acum_fondo + f
        self._frames_fondo -= 1
        if self._frames_fondo == 0:
            self.fondo = np.clip(self._acum_fondo / FRAMES_FONDO, 0, 255).astype(np.uint8)
            self._acum_fondo = None
            self.avisar("Fondo capturado", 2)

    # Etapas 2 a 4: segmentación y medición
    def procesar(self, frame):
        """Etapas 2-4 sobre un frame BGR. Devuelve (objetos, D, máscara)."""
        H, W = frame.shape[:2]
        if self.fondo is not None and self.fondo.shape != frame.shape:
            self.borrar_fondo()

        # Etapa 2: calcular el contraste con el fondo y suavizarlo.
        gris = a_gris(frame) if self.fondo is None else None
        D = suavizar(mapa_diferencia(frame, gris, self.fondo))

        # Etapa 3: binarizar, aplicar apertura y aplicar cierre.
        mask = morfologia(binarizar(D, self.umbral))

        # Aislamiento de cada objeto (componentes conexas)
        n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidatos = [k for k in range(1, n)
                      if AREA_MIN_PX <= stats[k, cv2.CC_STAT_AREA] <= AREA_MAX_FRAC * H * W]
        candidatos.sort(key=lambda k: -stats[k, cv2.CC_STAT_AREA])

        # Medir cada componente en su propio recorte.
        objetos = [self._medir_objeto(D, etiquetas, k, stats[k], W, H)
                   for k in candidatos[:MAX_OBJETOS]]
        return objetos, D, mask

    def _medir_objeto(self, D, etiquetas, k, st, W, H):
        x, y, w, h = (int(v) for v in st[:4])
        x0, y0 = max(x - MARGEN_ROI, 0), max(y - MARGEN_ROI, 0)
        x1, y1 = min(x + w + MARGEN_ROI, W), min(y + h + MARGEN_ROI, H)

        comp = (etiquetas[y0:y1, x0:x1] == k).astype(np.uint8)
        contornos, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contornos, key=cv2.contourArea)
        centro = (x + (w - 1) / 2, y + (h - 1) / 2)

        obj = {"valido": False, "roi": (x0, y0, x1, y1), "centro": centro,
               "contorno": cnt + np.array([x0, y0], dtype=np.int32),
               "bordes": None, "motivo": ""}

        margen = TAM_MORF // 2
        if x <= margen or y <= margen or x + w >= W - margen or y + h >= H - margen:
            obj["motivo"] = "fuera de cuadro"
            return obj

        contornos_region = [cnt]
        # La mitad del contraste interior aproxima la posición del borde suavizado.
        contraste = D[y0:y1, x0:x1]
        umbral_borde = 0.5 * float(np.median(contraste[comp != 0]))
        if umbral_borde > self.umbral:
            # Buscar cerca de la máscara las puntas recortadas por la apertura.
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            comp_expandido = cv2.dilate(comp, kernel, iterations=2)
            mascara_borde = (comp_expandido & (contraste >= umbral_borde)).astype(np.uint8)
            contornos_region, _ = cv2.findContours(
                mascara_borde, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

        # Rellenar contornos externos evita que estampados interiores cuenten como lados.
        region = np.zeros_like(comp)
        cv2.drawContours(region, contornos_region, -1, 1, thickness=-1)
        area_region = cv2.countNonZero(region)

        # Etapa 3: extraer los bordes de la región limpia.
        bordes = detectar_bordes(region)
        ys, xs = np.nonzero(bordes)
        obj["bordes"] = (ys + y0, xs + x0)
        pts = np.column_stack((xs + x0, ys + y0)).astype(np.float64)

        # Etapa 4: detectar las rectas con Hough y refinarlas.
        lado_min = max(1, area_region // max(w, h))
        lineas = hough_opencv(bordes, x0, y0, lado_min)
        lineas = [refinar_linea(r, t, pts) for r, t in lineas]

        # Detectar esquinas con Shi-Tomasi en la región del objeto.
        img_region = region.astype(np.float32) * 255
        esq = esquinas_opencv(img_region)
        esq = esq + np.array([x0, y0]) if len(esq) else esq

        # Confirmar cada intersección con una esquina distinta.
        vertices, lados_rect = formar_rectangulo(lineas)
        if vertices is None:
            obj["motivo"] = "sin 4 lados de Hough"
            return obj
        vertices = fusionar_vertices(vertices, esq)
        if vertices is None:
            obj["motivo"] = "sin 4 esquinas confirmadas"
            return obj

        # Validación geométrica: polígono coherente con la región segmentada
        xv, yv = vertices[:, 0], vertices[:, 1]
        area_poligono = 0.5 * abs(np.dot(xv, np.roll(yv, -1)) - np.dot(yv, np.roll(xv, -1)))
        if (not es_rectangulo(vertices) or
                abs(area_poligono / area_region - 1) > TOL_RELACION_AREA or
                xv.min() < x0 - 5 or yv.min() < y0 - 5 or xv.max() > x1 + 5 or yv.max() > y1 + 5):
            obj["motivo"] = "no rectangular"
            return obj

        # Cálculo métrico: distancia euclidiana entre vértices consecutivos
        lados = []
        for i in range(4):
            x1, y1 = vertices[i]
            x2, y2 = vertices[(i + 1) % 4]
            distancia = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            lados.append(distancia)
        ancho = (lados[0] + lados[2]) / 2
        alto = (lados[1] + lados[3]) / 2
        area_px = ancho * alto
        obj.update(valido=True, vertices=vertices, lineas=lados_rect,
                   lados=lados, area_px=area_px)
        return obj

    # Etapa 5: visualización
    @staticmethod
    def _texto(img, txt, org, escala=0.5, color=BLANCO, grosor=1):
        (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
        x, y = org
        cv2.rectangle(img, (x - 2, y - th - 3), (x + tw + 2, y + base), NEGRO, -1)
        cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)

    def dibujar(self, frame, objetos, fps, tam_vista=None, depuracion=False):
        """Etapa 5: bordes/líneas en verde, vértices en rojo, área y FPS."""
        H, W = frame.shape[:2]
        barra, pie = 126, 42
        escala = min(tam_vista[0] / W, tam_vista[1] / (H + barra + pie)) if tam_vista else 1.0
        escala = max(0.25, escala)
        ancho = round(W * escala)
        alto = round(H * escala)
        alto_barra = round(barra * escala)
        alto_total = round((H + barra + pie) * escala)
        vis = frame.copy()
        fac = self.factor()
        validos = [o for o in objetos if o["valido"]]
        rotulos = []

        if depuracion:
            for o in objetos:
                if o["valido"]:
                    continue
                cv2.drawContours(vis, [o["contorno"]], -1, AMARILLO, 1)
                x0, y0 = o["roi"][:2]
                rotulos.append((o["motivo"], x0 + 2, y0 + 14, 0.45, AMARILLO))

        for n, o in enumerate(validos, start=1):
            if o["bordes"] is not None:
                vis[o["bordes"][0], o["bordes"][1]] = VERDE
            vertices = o["vertices"]
            for i, (rho, teta) in enumerate(o["lineas"]):
                # Proyecta los extremos sobre la recta de Hough de ese lado.
                extremos = vertices[[i, (i + 1) % 4]]
                normal = np.array([math.cos(teta), math.sin(teta)])
                extremos = extremos + (rho - extremos @ normal)[:, None] * normal
                p1, p2 = np.rint(extremos * 16).astype(np.int32)
                cv2.line(vis, tuple(p1), tuple(p2), VERDE, 2, cv2.LINE_AA, shift=4)
            for p in np.rint(vertices * 16).astype(np.int32):
                cv2.circle(vis, tuple(p), 5 * 16, ROJO, -1, cv2.LINE_AA, shift=4)

            if len(validos) > 1:
                cx, cy = (int(v) for v in o["centro"])
                rotulos.append((str(n), cx, max(cy, 14), 0.5, BLANCO))

        # Ajustar la imagen primero y dibujar el texto en los píxeles de la ventana.
        salida = np.empty((alto_total, ancho, 3), dtype=frame.dtype)
        salida[:alto_barra] = (31, 25, 20)
        salida[alto_barra + alto:] = (31, 25, 20)
        vista = salida[alto_barra:alto_barra + alto]
        if (ancho, alto) != (W, H):
            interpolacion = cv2.INTER_LINEAR if escala > 1 else cv2.INTER_AREA
            cv2.resize(vis, (ancho, alto), dst=vista, interpolation=interpolacion)
        else:
            vista[:] = vis

        grosor = max(1, round(escala))
        for texto, x, y, tam, color in rotulos:
            self._texto(vista, texto, (round(x * escala), round(y * escala)),
                        tam * escala, color, grosor)

        fuente = cv2.FONT_HERSHEY_SIMPLEX
        secundario = (191, 177, 157)
        acento = (177, 228, 115)

        def texto_panel(texto, x, y, tam, color=BLANCO, grosor_base=1, limite=None):
            grosor_texto = max(1, round(grosor_base * escala))
            tam *= escala
            (ancho_texto, _), _ = cv2.getTextSize(texto, fuente, tam, grosor_texto)
            if limite is not None and ancho_texto > round(limite * escala):
                tam *= limite * escala / ancho_texto
                (ancho_texto, _), _ = cv2.getTextSize(texto, fuente, tam, grosor_texto)
            cv2.putText(salida, texto, (round(x * escala), round(y * escala)), fuente, tam,
                        color, grosor_texto, cv2.LINE_AA)
            return x + ancho_texto / escala

        texto_panel(f"{fps:.1f} FPS", 14, 20, 0.53, acento, 1.4)
        estado = "Calibrado" if fac else "Sin calibrar"
        texto_panel(estado, W - 113, 20, 0.46, acento if fac else AMARILLO)
        fondo = "Fondo capturado" if self.fondo is not None else "Sin fondo capturado"
        texto_panel(f"{fondo}  /  Umbral: {self.umbral}", 14, 38, 0.42, secundario)

        def panel_area(x, y, ancho_panel, alto_panel):
            p1 = (round(x * escala), round(y * escala))
            p2 = (round((x + ancho_panel) * escala), round((y + alto_panel) * escala))
            cv2.rectangle(salida, p1, p2, (49, 41, 34), -1)

        if not validos:
            panel_area(14, 48, W - 28, 66)
            texto_panel("Sin objetos detectados", 26, 86, 0.65, secundario, 1.3)

        columnas = max(1, min(len(validos), 4))
        ancho_panel = (W - 28 - 8 * (columnas - 1)) / columnas
        unico = len(validos) == 1
        unidad = "cm" if fac else "px"
        for i, objeto in enumerate(validos):
            x = 14 + (i % columnas) * (ancho_panel + 8)
            y = 48 + (i // columnas) * 38
            panel_area(x, y, ancho_panel, 66 if unico else 34)
            etiqueta = "AREA MEDIDA" if unico else f"Objeto {i + 1}"
            texto_panel(etiqueta, x + 11, y + (19 if unico else 12), 0.36, secundario)
            area_px = objeto["area_px"]
            if fac:
                factor_area = fac["factor_area_cm2_px2"]
                area_real = area_px * factor_area
                valor = f"{area_real:,.2f}"
            else:
                valor = f"{area_px:,.0f}"
            valor = valor.replace(",", " ").replace(".", ",")
            base = y + (55 if unico else 29)
            fin = texto_panel(valor, x + 11, base, 1.16 if unico else 0.56,
                              BLANCO, 2 if unico else 1.3, ancho_panel - 55)
            fin_unidad = texto_panel(unidad, fin + 7, base, 0.52 if unico else 0.35, acento)
            # Dibujar el superíndice por separado para usar la fuente de OpenCV.
            texto_panel("2", fin_unidad + 1, base - (8 if unico else 5),
                        0.32 if unico else 0.23, acento)

        # Barra inferior: mensaje o ayuda
        if self.calibrando:
            pie = "CALIBRANDO... %d/%d" % (len(self._muestras_calib), FRAMES_CALIBRACION)
        elif self._frames_fondo > 0:
            pie = "CAPTURANDO FONDO... %d" % self._frames_fondo
        elif time.time() < self._t_mensaje:
            pie = self._mensaje
        else:
            pie = "[+] / [-] Umbral    [R] Borrar fondo    [Q] Salir"
        texto_panel("[C] Calibrar    [B] Fondo    [D] Diagnostico",
                    14, barra + H + 16, 0.44, BLANCO, limite=W - 28)
        texto_panel(pie, 14, barra + H + 33, 0.40, secundario, limite=W - 28)
        return salida


# ==============================================================================
# ETAPA 1: ADQUISICIÓN DE VIDEO
# ==============================================================================
def abrir_camara(indice):
    """Abre la fuente por índice. En Windows se intenta primero DirectShow."""
    cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(indice)
    if os.name == "nt" and not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(indice)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("No se pudo abrir la camara %d. Pruebe INDICE_CAMARA = 1 o 2 "
                           "y verifique que el cliente de DroidCam este conectado." % indice)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO_CAPTURA)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO_CAPTURA)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def ajustar_tamano(frame):
    """Ajusta el ancho del fotograma conservando su proporción."""
    h, w = frame.shape[:2]
    if w == ANCHO_CAPTURA:
        return frame
    s = ANCHO_CAPTURA / w
    return cv2.resize(frame, (ANCHO_CAPTURA, int(round(h * s))), interpolation=cv2.INTER_AREA)


# ==============================================================================
# PROGRAMA PRINCIPAL
# ==============================================================================
def main():
    indice = int(sys.argv[1]) if len(sys.argv) > 1 else INDICE_CAMARA
    cap = abrir_camara(indice)
    try:
        medidor = MedidorAreas()
        cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(VENTANA, ANCHO_VENTANA, ALTO_VENTANA)
        tam_vista = (ANCHO_VENTANA, ALTO_VENTANA)
        depuracion = False
        fps, inicio_fps = 0.0, time.perf_counter()
        mostrados, fallos = 0, 0
        print(__doc__.split("TECLAS")[1].split("USO")[0])

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                fallos += 1
                if fallos > 30:
                    print("Se perdio la senal de la camara.")
                    break
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27) or cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                    break
                continue
            fallos = 0
            medidor.configurar_captura(indice, frame.shape)
            frame = ajustar_tamano(frame)

            medidor.paso_fondo(frame)
            objetos, D, mask = medidor.procesar(frame)
            medidor.paso_calibracion(objetos)
            cv2.imshow(VENTANA, medidor.dibujar(frame, objetos, fps, tam_vista, depuracion))
            if depuracion:
                dd = np.clip(D * 3, 0, 255).astype(np.uint8)
                panel = np.hstack((dd, mask * 255))
                cv2.imshow("Depuracion: D (x3) | mascara", cv2.resize(panel, None, fx=0.5, fy=0.5))

            tecla = cv2.waitKey(1) & 0xFF
            mostrados += 1
            ahora = time.perf_counter()
            if ahora - inicio_fps >= 1.0:
                fps = mostrados / (ahora - inicio_fps)
                mostrados, inicio_fps = 0, ahora

            if tecla in (ord("q"), 27):
                break
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break
            try:
                _, _, ancho, alto = cv2.getWindowImageRect(VENTANA)
            except cv2.error:
                pass
            else:
                if ancho > 0 and alto > 0:
                    tam_vista = (ancho, alto)
            if tecla == ord("b"):
                medidor.iniciar_fondo()
            elif tecla == ord("r"):
                medidor.borrar_fondo()
                medidor.avisar("Fondo borrado (segmentacion por nivel de piso)", 2)
            elif tecla == ord("c"):
                medidor.iniciar_calibracion()
            elif tecla in (ord("+"), ord("="), ord("-"), ord("_")):
                delta = 5 if tecla in (ord("+"), ord("=")) else -5
                medidor.umbral = max(5, min(medidor.umbral + delta, 250))
                medidor.avisar("Umbral = %d" % medidor.umbral, 1.5)
            elif tecla == ord("d"):
                depuracion = not depuracion
                if not depuracion:
                    cv2.destroyWindow("Depuracion: D (x3) | mascara")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
