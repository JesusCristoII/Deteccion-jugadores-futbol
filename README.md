# Deteccion-jugadores-futbol

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

Este repositorio contiene una solución de **Computer Vision** diseñada para la detección y seguimiento automático de jugadores y el balón en vídeos de partidos de fútbol. El sistema mejora la visualización táctica mediante la inserción de marcadores dinámicos.

---

## 🌟 Características principales

El sistema procesa el flujo de vídeo y aplica tres capas de inteligencia visual:

* **Identificación de Jugadores:** Se localiza a cada deportista mediante algoritmos de detección de objetos.
* **Anillos Dinámicos por Equipo:** Se dibuja una circunferencia en la base de cada jugador. El color de este anillo se asigna automáticamente analizando el **color predominante de la camiseta** de cada equipo.
* **Tracking del Balón:** El esférico se resalta con un **contorno rojo intenso**, garantizando su visibilidad incluso en desplazamientos de alta velocidad.

---

## 🛠️ Tecnologías utilizadas

* **Lenguaje:** Python
* **Visión Artificial:** OpenCV / Ultralytics (YOLO)
* **Lógica de Color:** Análisis de histogramas / K-Means Clustering
* **Seguimiento:** Sort/ByteTrack (para mantener la ID de los jugadores)

---
