#!/usr/bin/env python3
"""Create a metrically sized A4 ChArUco board PDF (5x7, 30/22 mm)."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader

OUT = Path(__file__).resolve().parent
SQUARES_X, SQUARES_Y = 5, 7
SQUARE_MM, MARKER_MM = 30.0, 22.0
DPI = 300
W_MM, H_MM = SQUARES_X * SQUARE_MM, SQUARES_Y * SQUARE_MM
DW, DH = round(W_MM / 25.4 * DPI), round(H_MM / 25.4 * DPI)
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
if hasattr(cv2.aruco, 'CharucoBoard_create'):
    board = cv2.aruco.CharucoBoard_create(SQUARES_X, SQUARES_Y, SQUARE_MM/1000.0, MARKER_MM/1000.0, dictionary)
else:
    board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_MM/1000.0, MARKER_MM/1000.0, dictionary)
if hasattr(board, 'generateImage'):
    img = board.generateImage((DW, DH), marginSize=0)
else:
    img = board.draw((DW, DH), marginSize=0)
pdf = OUT / 'charuco_A4_5x7_30mm_22mm.pdf'
c = canvas.Canvas(str(pdf), pagesize=A4)
PAGE_W, PAGE_H = A4
x = (PAGE_W - W_MM * mm) / 2
y = (PAGE_H - H_MM * mm) / 2
c.drawImage(ImageReader(Image.fromarray(img)), x, y, width=W_MM*mm, height=H_MM*mm, mask='auto')
c.setFont('Helvetica', 8)
c.drawCentredString(PAGE_W/2, y - 16, '5 x 7 squares / square 30 mm / marker 22 mm / DICT_4X4_50')
c.drawCentredString(PAGE_W/2, y - 26, 'Print at 100% actual size. Measure a square with a ruler.')
c.save()
print(pdf)
