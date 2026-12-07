#!/usr/bin/env python3
"""Mede o plano de trabalho com a própria caneta, sem copiar números do tablet.

Você leva a ponta da caneta (pelo tablet ou em freedrive) a 3 pontos no papel e aperta Enter
em cada um. O script lê a posição do TCP pelo RTDE, faz a média de 1 s (elimina a flutuação)
e calcula a orientação do plano. No fim, imprime o valor pronto para o repetibilidade.py:

    --plano=rx,ry,rz

Pontos (encoste de leve, com a mesma compressão da mola nos três):
    1  origem: onde o desenho vai começar (ponto A)
    2  um ponto no sentido em que a reta deve andar (eixo X do desenho), de preferência a 200 mm ou mais
    3  um ponto do lado para onde os "dentes" do zigue-zague devem subir (eixo Y do desenho)

Uso:  python medir_plano.py --ip 192.168.0.100
Só lê dados; não move o robô.
"""

import argparse
import math
import time

from rtde_receive import RTDEReceiveInterface


def media_posicao(rtde_r, segundos=1.0):
    amostras = []
    fim = time.time() + segundos
    while time.time() < fim:
        amostras.append(rtde_r.getActualTCPPose()[:3])
        time.sleep(0.008)
    n = len(amostras)
    media = [sum(a[i] for a in amostras) / n for i in range(3)]
    espalhamento = max(math.dist(a, media) for a in amostras)
    return media, espalhamento


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def norma(v):
    return math.sqrt(sum(x * x for x in v))


def unit(v):
    n = norma(v)
    return [x / n for x in v]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def rotvec_de_eixos(ex, ey, ez):
    """Matriz de colunas (ex, ey, ez) -> vetor de rotação (rad), via quatérnio (estável perto de 180°)."""
    m = [[ex[0], ey[0], ez[0]], [ex[1], ey[1], ez[1]], [ex[2], ey[2], ez[2]]]
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = 2 * math.sqrt(tr + 1)
        w, x, y, z = 0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = 2 * math.sqrt(1 + m[0][0] - m[1][1] - m[2][2])
        w, x, y, z = (m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = 2 * math.sqrt(1 + m[1][1] - m[0][0] - m[2][2])
        w, x, y, z = (m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s
    else:
        s = 2 * math.sqrt(1 + m[2][2] - m[0][0] - m[1][1])
        w, x, y, z = (m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    nv = math.sqrt(x * x + y * y + z * z)
    if nv < 1e-12:
        return [0.0, 0.0, 0.0]
    ang = 2 * math.atan2(nv, w)
    return [ang * x / nv, ang * y / nv, ang * z / nv]


def plano_de_pontos(p1, p2, p3):
    """X = 1→2; Y = perpendicular a X, do lado do ponto 3; Z = X × Y (pode apontar para baixo:
    o repetibilidade.py sempre sobe a caneta no sentido que se afasta da mesa)."""
    ex = unit(sub(p2, p1))
    ez = unit(cross(ex, sub(p3, p1)))
    ey = cross(ez, ex)
    return ex, ey, ez


def main():
    p = argparse.ArgumentParser(description="Mede o plano de trabalho por 3 pontos tocados com a caneta.")
    p.add_argument("--ip", required=True)
    a = p.parse_args()

    rtde_r = RTDEReceiveInterface(a.ip)
    nomes = ["1 (ORIGEM, onde o desenho começa)",
             "2 (no sentido do eixo X do desenho, de preferência a 200 mm ou mais do ponto 1)",
             "3 (do lado para onde o eixo Y do desenho deve apontar)"]
    pts = []
    for nome in nomes:
        input(f"\nLeve a ponta da caneta ao ponto {nome}, solte o robô e pressione Enter...")
        pos, esp = media_posicao(rtde_r)
        pts.append(pos)
        print(f"  lido (mm): X={pos[0] * 1e3:.2f} Y={pos[1] * 1e3:.2f} Z={pos[2] * 1e3:.2f}"
              f"   (flutuação durante a leitura: {esp * 1e3:.3f} mm)")
    rtde_r.disconnect()

    d12, d13 = math.dist(pts[0], pts[1]), math.dist(pts[0], pts[2])
    if d12 < 0.05 or d13 < 0.03:
        print("\nERRO: pontos muito próximos (1→2 precisa de ≥ 50 mm e 1→3 de ≥ 30 mm). Repita.")
        return 1
    ex, ey, ez = plano_de_pontos(*pts)
    rv = rotvec_de_eixos(ex, ey, ez)

    giro = math.degrees(math.atan2(ex[1], ex[0]))
    incl = math.degrees(math.acos(min(1.0, abs(ez[2]))))
    print(f"\nDistâncias: 1→2 = {d12 * 1e3:.1f} mm, 1→3 = {d13 * 1e3:.1f} mm")
    print(f"Eixo X do desenho na Base: {[round(c, 4) for c in ex]}  (girado {giro:.1f}° do X da Base)")
    print(f"Inclinação do plano em relação à horizontal da Base: {incl:.2f}°")
    print("\nUse no repetibilidade.py (com o sinal de igual):")
    print(f"    --plano={rv[0]:.4f},{rv[1]:.4f},{rv[2]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
