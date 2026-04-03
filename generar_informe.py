#!/usr/bin/env python3
"""Genera gráficos PNG e informe HTML de los benchmarks TTS y STT."""

import json
import os
import sys
import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

RESULTADOS_DIR = os.path.join(os.path.dirname(__file__), "resultados")


def cargar_json(nombre):
    ruta = os.path.join(RESULTADOS_DIR, nombre)
    if not os.path.exists(ruta):
        return None
    with open(ruta, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# GRÁFICOS TTS
# ============================================================
def graficos_tts(datos):
    resultados = datos["resultados"]

    pyttsx3 = [r for r in resultados if r["motor"] == "pyttsx3"]
    piper = [r for r in resultados if r["motor"] == "piper"]

    # --- Fig 1: Comparativa general RTF + RAM ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Benchmark TTS — RPi4 (aarch64, 4GB RAM)", fontsize=14, fontweight="bold")

    nombres = [r["nombre"].replace("pyttsx3_", "espeak\n").replace("piper_", "piper\n") for r in resultados]
    colores = ["#4CAF50" if r["motor"] == "pyttsx3" else "#2196F3" for r in resultados]

    # RTF
    ax = axes[0]
    rtfs = [r["promedios"]["rtf"] for r in resultados]
    bars = ax.bar(range(len(nombres)), rtfs, color=colores)
    ax.set_xticks(range(len(nombres)))
    ax.set_xticklabels(nombres, fontsize=7, rotation=0)
    ax.set_ylabel("RTF (menor = mejor)")
    ax.set_title("Real-Time Factor")
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label="Tiempo real")
    ax.legend(fontsize=8)
    for bar, val in zip(bars, rtfs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha='center', fontsize=7)

    # RAM
    ax = axes[1]
    rams = [r["promedios"]["ram_pico_mb"] for r in resultados]
    bars = ax.bar(range(len(nombres)), rams, color=colores)
    ax.set_xticks(range(len(nombres)))
    ax.set_xticklabels(nombres, fontsize=7)
    ax.set_ylabel("RAM pico (MB)")
    ax.set_title("Consumo de memoria")
    for bar, val in zip(bars, rams):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.0f}", ha='center', fontsize=7)

    # Tiempo de síntesis
    ax = axes[2]
    tiempos = [r["promedios"]["tiempo_sintesis_s"] for r in resultados]
    bars = ax.bar(range(len(nombres)), tiempos, color=colores)
    ax.set_xticks(range(len(nombres)))
    ax.set_xticklabels(nombres, fontsize=7)
    ax.set_ylabel("Tiempo síntesis (s)")
    ax.set_title("Latencia de síntesis")
    for bar, val in zip(bars, tiempos):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.3f}", ha='center', fontsize=7)

    # Leyenda manual
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#4CAF50', label='pyttsx3 (espeak)'),
                       Patch(facecolor='#2196F3', label='Piper')]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2, fontsize=10)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    ruta = os.path.join(RESULTADOS_DIR, "tts_comparativa_general.png")
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f"  [OK] {ruta}")

    # --- Fig 2: pyttsx3 rate vs duración audio ---
    if pyttsx3:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("pyttsx3 (espeak) — Impacto del rate", fontsize=14, fontweight="bold")

        rates = [r["config"]["rate"] for r in pyttsx3]
        dur_audio = [r["promedios"]["duracion_audio_s"] for r in pyttsx3]
        t_sint = [r["promedios"]["tiempo_sintesis_s"] for r in pyttsx3]

        ax = axes[0]
        ax.plot(rates, dur_audio, 'o-', color='#4CAF50', linewidth=2, markersize=8)
        ax.set_xlabel("Rate (palabras/min)")
        ax.set_ylabel("Duración audio (s)")
        ax.set_title("Rate vs Duración del audio generado")
        ax.grid(True, alpha=0.3)
        for x, y in zip(rates, dur_audio):
            ax.annotate(f"{y:.2f}s", (x, y), textcoords="offset points", xytext=(0, 10), fontsize=9, ha='center')

        ax = axes[1]
        ax.plot(rates, t_sint, 'o-', color='#FF9800', linewidth=2, markersize=8)
        ax.set_xlabel("Rate (palabras/min)")
        ax.set_ylabel("Tiempo síntesis (s)")
        ax.set_title("Rate vs Tiempo de síntesis")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, max(t_sint) * 1.5)
        for x, y in zip(rates, t_sint):
            ax.annotate(f"{y:.3f}s", (x, y), textcoords="offset points", xytext=(0, 10), fontsize=9, ha='center')

        plt.tight_layout()
        ruta = os.path.join(RESULTADOS_DIR, "tts_pyttsx3_rates.png")
        plt.savefig(ruta, dpi=150)
        plt.close()
        print(f"  [OK] {ruta}")

    # --- Fig 3: Piper parámetros ---
    if piper:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Piper TTS — Impacto de parámetros", fontsize=14, fontweight="bold")

        nombres_p = [r["nombre"].replace("piper_", "") for r in piper]
        rtfs_p = [r["promedios"]["rtf"] for r in piper]
        dur_p = [r["promedios"]["duracion_audio_s"] for r in piper]
        sint_p = [r["promedios"]["tiempo_sintesis_s"] for r in piper]

        ax = axes[0]
        x = np.arange(len(nombres_p))
        bars = ax.bar(x, rtfs_p, color='#2196F3')
        ax.set_xticks(x)
        ax.set_xticklabels(nombres_p)
        ax.set_ylabel("RTF")
        ax.set_title("RTF por configuración")
        ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label="Tiempo real")
        ax.legend(fontsize=8)
        for bar, val in zip(bars, rtfs_p):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha='center', fontsize=9)

        ax = axes[1]
        width = 0.35
        bars1 = ax.bar(x - width/2, sint_p, width, label='Síntesis', color='#FF5722')
        bars2 = ax.bar(x + width/2, dur_p, width, label='Dur. Audio', color='#8BC34A')
        ax.set_xticks(x)
        ax.set_xticklabels(nombres_p)
        ax.set_ylabel("Tiempo (s)")
        ax.set_title("Síntesis vs Duración audio")
        ax.legend()

        plt.tight_layout()
        ruta = os.path.join(RESULTADOS_DIR, "tts_piper_params.png")
        plt.savefig(ruta, dpi=150)
        plt.close()
        print(f"  [OK] {ruta}")


# ============================================================
# GRÁFICOS STT
# ============================================================
def graficos_stt(datos):
    resultados = [r for r in datos["resultados"] if "skip" not in r and "error" not in r]

    whisper = [r for r in resultados if r["motor"] == "faster-whisper"]
    vosk = [r for r in resultados if r["motor"] == "vosk"]

    todos = whisper + vosk

    # --- Fig 1: Comparativa general WER + RTF + RAM ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Benchmark STT — RPi4 (aarch64, 4GB RAM)", fontsize=14, fontweight="bold")

    nombres = []
    for r in todos:
        n = r["nombre"]
        n = n.replace("whisper-", "w-").replace("_int8", "\nint8").replace("_float32", "\nfp32")
        n = n.replace("_beam", "\nbeam").replace("_best", " best")
        nombres.append(n)

    colores = ["#FF9800" if r["motor"] == "faster-whisper" else "#9C27B0" for r in todos]

    # WER
    ax = axes[0]
    wers = [r["promedios"]["wer"] for r in todos]
    bars = ax.bar(range(len(nombres)), wers, color=colores)
    ax.set_xticks(range(len(nombres)))
    ax.set_xticklabels(nombres, fontsize=6, rotation=0)
    ax.set_ylabel("WER (menor = mejor)")
    ax.set_title("Word Error Rate")
    for bar, val in zip(bars, wers):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha='center', fontsize=6)

    # RTF
    ax = axes[1]
    rtfs = [r["promedios"]["rtf"] for r in todos]
    bars = ax.bar(range(len(nombres)), rtfs, color=colores)
    ax.set_xticks(range(len(nombres)))
    ax.set_xticklabels(nombres, fontsize=6)
    ax.set_ylabel("RTF (menor = mejor)")
    ax.set_title("Real-Time Factor")
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label="Tiempo real")
    ax.legend(fontsize=8)
    for bar, val in zip(bars, rtfs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.2f}", ha='center', fontsize=6)

    # RAM
    ax = axes[2]
    rams = [r["promedios"]["ram_pico_mb"] for r in todos]
    bars = ax.bar(range(len(nombres)), rams, color=colores)
    ax.set_xticks(range(len(nombres)))
    ax.set_xticklabels(nombres, fontsize=6)
    ax.set_ylabel("RAM pico (MB)")
    ax.set_title("Consumo de memoria")
    for bar, val in zip(bars, rams):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.0f}", ha='center', fontsize=6)

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#FF9800', label='faster-whisper'),
                       Patch(facecolor='#9C27B0', label='Vosk')]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2, fontsize=10)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    ruta = os.path.join(RESULTADOS_DIR, "stt_comparativa_general.png")
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f"  [OK] {ruta}")

    # --- Fig 2: Whisper beam_size impact (tiny int8) ---
    tiny_int8 = [r for r in whisper if "tiny" in r["nombre"] and "int8" in r["nombre"]]
    if len(tiny_int8) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("faster-whisper tiny int8 — Impacto del beam_size", fontsize=14, fontweight="bold")

        beams = [r["config"]["beam_size"] for r in tiny_int8]
        wers_b = [r["promedios"]["wer"] for r in tiny_int8]
        rtfs_b = [r["promedios"]["rtf"] for r in tiny_int8]

        ax = axes[0]
        ax.plot(beams, wers_b, 'o-', color='#FF9800', linewidth=2, markersize=8)
        ax.set_xlabel("beam_size")
        ax.set_ylabel("WER")
        ax.set_title("beam_size vs Precisión (WER)")
        ax.grid(True, alpha=0.3)
        for x, y in zip(beams, wers_b):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 10), fontsize=10, ha='center')

        ax = axes[1]
        ax.plot(beams, rtfs_b, 'o-', color='#F44336', linewidth=2, markersize=8)
        ax.set_xlabel("beam_size")
        ax.set_ylabel("RTF")
        ax.set_title("beam_size vs Velocidad (RTF)")
        ax.grid(True, alpha=0.3)
        for x, y in zip(beams, rtfs_b):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 10), fontsize=10, ha='center')

        plt.tight_layout()
        ruta = os.path.join(RESULTADOS_DIR, "stt_whisper_beam_size.png")
        plt.savefig(ruta, dpi=150)
        plt.close()
        print(f"  [OK] {ruta}")

    # --- Fig 3: tiny vs base ---
    tiny_b1 = [r for r in whisper if "tiny" in r["nombre"] and "beam1" in r["nombre"] and "int8" in r["nombre"]]
    base_b1 = [r for r in whisper if "base" in r["nombre"] and "beam1" in r["nombre"] and "int8" in r["nombre"]]
    if tiny_b1 and base_b1:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        fig.suptitle("tiny vs base (int8, beam=1) — Trade-off WER vs RTF", fontsize=14, fontweight="bold")

        for r, color, marker in [(tiny_b1[0], '#FF9800', 'o'), (base_b1[0], '#E91E63', 's')]:
            ax.scatter(r["promedios"]["rtf"], r["promedios"]["wer"],
                      s=r["promedios"]["ram_pico_mb"], color=color, marker=marker,
                      alpha=0.7, edgecolors='black', linewidth=1)
            ax.annotate(r["nombre"].replace("whisper-", ""),
                       (r["promedios"]["rtf"], r["promedios"]["wer"]),
                       textcoords="offset points", xytext=(10, 5), fontsize=10)

        if vosk:
            v = vosk[0]
            ax.scatter(v["promedios"]["rtf"], v["promedios"]["wer"],
                      s=v["promedios"]["ram_pico_mb"], color='#9C27B0', marker='^',
                      alpha=0.7, edgecolors='black', linewidth=1)
            ax.annotate("vosk", (v["promedios"]["rtf"], v["promedios"]["wer"]),
                       textcoords="offset points", xytext=(10, 5), fontsize=10)

        ax.set_xlabel("RTF (menor = más rápido)")
        ax.set_ylabel("WER (menor = más preciso)")
        ax.set_title("Tamaño burbuja = RAM pico (MB)")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        ruta = os.path.join(RESULTADOS_DIR, "stt_tradeoff.png")
        plt.savefig(ruta, dpi=150)
        plt.close()
        print(f"  [OK] {ruta}")

    # --- Fig 4: VAD impact ---
    vad_results = [r for r in whisper if "promedios_vad" in r]
    if vad_results:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Efecto del VAD filter (beam_size=1)", fontsize=14, fontweight="bold")

        nombres_v = [r["nombre"].replace("whisper-", "") for r in vad_results]
        x = np.arange(len(nombres_v))
        width = 0.35

        wer_sin = [r["promedios"]["wer"] for r in vad_results]
        wer_con = [r["promedios_vad"]["wer"] for r in vad_results]

        ax = axes[0]
        ax.bar(x - width/2, wer_sin, width, label="Sin VAD", color="#FF9800")
        ax.bar(x + width/2, wer_con, width, label="Con VAD", color="#4CAF50")
        ax.set_xticks(x)
        ax.set_xticklabels(nombres_v, fontsize=8)
        ax.set_ylabel("WER")
        ax.set_title("WER: Sin VAD vs Con VAD")
        ax.legend()

        rtf_sin = [r["promedios"]["rtf"] for r in vad_results]
        rtf_con = [r["promedios_vad"]["rtf"] for r in vad_results]

        ax = axes[1]
        ax.bar(x - width/2, rtf_sin, width, label="Sin VAD", color="#FF9800")
        ax.bar(x + width/2, rtf_con, width, label="Con VAD", color="#4CAF50")
        ax.set_xticks(x)
        ax.set_xticklabels(nombres_v, fontsize=8)
        ax.set_ylabel("RTF")
        ax.set_title("RTF: Sin VAD vs Con VAD")
        ax.legend()

        plt.tight_layout()
        ruta = os.path.join(RESULTADOS_DIR, "stt_vad_impact.png")
        plt.savefig(ruta, dpi=150)
        plt.close()
        print(f"  [OK] {ruta}")


# ============================================================
# INFORME HTML
# ============================================================
def generar_html(datos_tts, datos_stt):
    fecha = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Benchmark STT/TTS — RPi4 TurtleBot4</title>
<style>
    body {{ font-family: 'Segoe UI', Tahoma, sans-serif; max-width: 1200px; margin: 0 auto;
           padding: 20px; background: #f5f5f5; color: #333; }}
    h1 {{ color: #1a237e; border-bottom: 3px solid #1a237e; padding-bottom: 10px; }}
    h2 {{ color: #283593; margin-top: 40px; }}
    h3 {{ color: #3949ab; }}
    table {{ border-collapse: collapse; width: 100%; margin: 15px 0; background: white;
             box-shadow: 0 1px 3px rgba(0,0,0,0.12); }}
    th {{ background: #1a237e; color: white; padding: 10px 12px; text-align: left; font-size: 13px; }}
    td {{ padding: 8px 12px; border-bottom: 1px solid #e0e0e0; font-size: 13px; }}
    tr:hover {{ background: #e8eaf6; }}
    .mejor {{ background: #c8e6c9 !important; font-weight: bold; }}
    .peor {{ background: #ffcdd2 !important; }}
    .nota {{ background: #fff3e0; border-left: 4px solid #ff9800; padding: 12px 16px;
             margin: 15px 0; border-radius: 4px; }}
    .conclusion {{ background: #e8eaf6; border-left: 4px solid #1a237e; padding: 12px 16px;
                   margin: 15px 0; border-radius: 4px; }}
    .grafico {{ text-align: center; margin: 20px 0; }}
    .grafico img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 11px;
              font-weight: bold; color: white; }}
    .badge-green {{ background: #4CAF50; }}
    .badge-orange {{ background: #FF9800; }}
    .badge-red {{ background: #F44336; }}
    .badge-blue {{ background: #2196F3; }}
    .header-info {{ display: flex; gap: 20px; flex-wrap: wrap; margin: 15px 0; }}
    .header-info div {{ background: white; padding: 12px 20px; border-radius: 8px;
                        box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
    .metric {{ font-size: 24px; font-weight: bold; color: #1a237e; }}
    .metric-label {{ font-size: 12px; color: #666; }}
</style>
</head>
<body>
<h1>Benchmark STT / TTS — RPi4 TurtleBot4</h1>
<p>Generado: {fecha}</p>
"""

    # --- Hardware info ---
    hw = datos_tts.get("hardware", {}) if datos_tts else (datos_stt.get("hardware", {}) if datos_stt else {})
    html += f"""
<div class="header-info">
    <div><span class="metric">{hw.get('plataforma', 'aarch64')}</span><br><span class="metric-label">Arquitectura</span></div>
    <div><span class="metric">{hw.get('cpu_cores', 4)}</span><br><span class="metric-label">CPU Cores</span></div>
    <div><span class="metric">{hw.get('ram_total_mb', 3790):.0f} MB</span><br><span class="metric-label">RAM Total</span></div>
</div>
"""

    # ==================== TTS ====================
    if datos_tts:
        resultados_tts = datos_tts["resultados"]
        pyttsx3 = [r for r in resultados_tts if r["motor"] == "pyttsx3"]
        piper = [r for r in resultados_tts if r["motor"] == "piper"]

        html += """
<h2>1. Benchmark TTS (Text-to-Speech)</h2>
<p>Comparativa entre <span class="badge badge-green">pyttsx3 (espeak)</span> y
   <span class="badge badge-blue">Piper TTS</span> con variación de parámetros.</p>

<div class="grafico"><img src="tts_comparativa_general.png" alt="TTS Comparativa General"></div>
"""
        # Tabla general
        html += """
<h3>1.1 Tabla comparativa completa</h3>
<table>
<tr><th>Config</th><th>Motor</th><th>Carga (s)</th><th>RAM (MB)</th>
    <th>Síntesis (s)</th><th>Dur. Audio (s)</th><th>RTF</th><th>CPU%</th></tr>
"""
        # Find best values
        all_rtf = [r["promedios"]["rtf"] for r in resultados_tts]
        all_ram = [r["promedios"]["ram_pico_mb"] for r in resultados_tts]
        best_rtf = min(all_rtf)
        best_ram = min(all_ram)

        for r in resultados_tts:
            p = r["promedios"]
            rtf_class = ' class="mejor"' if p["rtf"] == best_rtf else ""
            ram_class = ' class="mejor"' if p["ram_pico_mb"] == best_ram else ""
            html += f"""<tr>
    <td><b>{r['nombre']}</b></td><td>{r['motor']}</td>
    <td>{r['tiempo_carga_s']}</td><td{ram_class}>{p['ram_pico_mb']}</td>
    <td>{p['tiempo_sintesis_s']}</td><td>{p['duracion_audio_s']}</td>
    <td{rtf_class}>{p['rtf']}</td><td>{p['cpu_pct']}%</td></tr>\n"""
        html += "</table>\n"

        # pyttsx3 rates
        if pyttsx3:
            html += """
<h3>1.2 pyttsx3 — Impacto del rate</h3>
<div class="grafico"><img src="tts_pyttsx3_rates.png" alt="pyttsx3 rates"></div>
<div class="nota"><b>Nota:</b> El rate controla la velocidad de habla (palabras/min).
Rate 160 es el valor actual en producción. La síntesis es instantánea (~15ms) en todos los rates.
El rate solo afecta la duración del audio resultante, no el coste computacional.</div>
"""

        # Piper params
        if piper:
            html += """
<h3>1.3 Piper — Impacto de parámetros</h3>
<div class="grafico"><img src="tts_piper_params.png" alt="Piper params"></div>
<table>
<tr><th>Config</th><th>length_scale</th><th>noise_scale</th><th>noise_w</th>
    <th>Síntesis (s)</th><th>Dur. Audio (s)</th><th>RTF</th></tr>
"""
            for r in piper:
                c = r["config"]
                p = r["promedios"]
                html += f"""<tr><td>{r['nombre']}</td><td>{c['length_scale']}</td>
    <td>{c['noise_scale']}</td><td>{c['noise_w']}</td>
    <td>{p['tiempo_sintesis_s']}</td><td>{p['duracion_audio_s']}</td><td>{p['rtf']}</td></tr>\n"""
            html += """</table>
<div class="nota"><b>Nota:</b> <code>length_scale</code> controla la velocidad del habla
(menor = más rápido). <code>noise_scale</code> y <code>noise_w</code> controlan la variabilidad
de la voz. En la RPi4, Piper tiene RTF ~1.0 (apenas tiempo real), usando 2 cores al 200%.</div>
"""

        # Conclusión TTS
        html += """
<div class="conclusion">
<h3>Conclusión TTS</h3>
<ul>
<li><b>pyttsx3 (espeak) es la opción correcta para la RPi4</b>: síntesis instantánea (~15ms),
    18 MB de RAM, RTF ~0.01 (100x más rápido que tiempo real).</li>
<li><b>Piper no es viable</b> en RPi4: RTF ~1.0 (apenas tiempo real), 180-211 MB de RAM,
    200% CPU. Cada frase tarda 1.4-2s en sintetizar, inaceptable para respuestas interactivas.</li>
<li>Para pyttsx3, <b>rate=160 es óptimo</b>: buen equilibrio entre velocidad de habla y
    claridad. Rates mayores (200-250) son demasiado rápidos para comprensión cómoda.</li>
</ul>
</div>
"""

    # ==================== STT ====================
    if datos_stt:
        resultados_stt = [r for r in datos_stt["resultados"] if "skip" not in r and "error" not in r]
        whisper = [r for r in resultados_stt if r["motor"] == "faster-whisper"]
        vosk = [r for r in resultados_stt if r["motor"] == "vosk"]

        html += """
<h2>2. Benchmark STT (Speech-to-Text)</h2>
<p>Comparativa entre <span class="badge badge-orange">faster-whisper</span> y
   <span class="badge badge-blue" style="background:#9C27B0">Vosk</span>
   con variación de modelo, beam_size y compute_type.</p>

<div class="grafico"><img src="stt_comparativa_general.png" alt="STT Comparativa General"></div>
"""
        # Tabla general
        html += """
<h3>2.1 Tabla comparativa completa</h3>
<table>
<tr><th>Config</th><th>Motor</th><th>Carga (s)</th><th>RAM (MB)</th>
    <th>WER</th><th>Tiempo (s)</th><th>RTF</th><th>CPU%</th></tr>
"""
        all_wer = [r["promedios"]["wer"] for r in resultados_stt]
        all_rtf_stt = [r["promedios"]["rtf"] for r in resultados_stt]
        best_wer = min(all_wer)
        best_rtf_stt = min(all_rtf_stt)

        for r in resultados_stt:
            p = r["promedios"]
            wer_class = ' class="mejor"' if p["wer"] == best_wer else ""
            rtf_class = ' class="mejor"' if p["rtf"] == best_rtf_stt else ""
            html += f"""<tr>
    <td><b>{r['nombre']}</b></td><td>{r['motor']}</td>
    <td>{r.get('tiempo_carga_s', 'N/A')}</td><td>{p['ram_pico_mb']}</td>
    <td{wer_class}>{p['wer']}</td><td>{p['tiempo_s']}</td>
    <td{rtf_class}>{p['rtf']}</td><td>{p['cpu_pct']}%</td></tr>\n"""
        html += "</table>\n"

        # beam_size
        if os.path.exists(os.path.join(RESULTADOS_DIR, "stt_whisper_beam_size.png")):
            html += """
<h3>2.2 faster-whisper — Impacto del beam_size</h3>
<div class="grafico"><img src="stt_whisper_beam_size.png" alt="beam_size impact"></div>
<div class="nota"><b>Nota:</b> Aumentar beam_size mejora ligeramente la precisión (WER)
pero incrementa el tiempo de inferencia proporcionalmente. En la RPi4, beam_size=1 ofrece
el mejor equilibrio velocidad/precisión.</div>
"""

        # Trade-off
        if os.path.exists(os.path.join(RESULTADOS_DIR, "stt_tradeoff.png")):
            html += """
<h3>2.3 Trade-off: Precisión vs Velocidad vs RAM</h3>
<div class="grafico"><img src="stt_tradeoff.png" alt="STT Trade-off"></div>
"""

        # VAD
        if os.path.exists(os.path.join(RESULTADOS_DIR, "stt_vad_impact.png")):
            html += """
<h3>2.4 Efecto del VAD filter</h3>
<div class="grafico"><img src="stt_vad_impact.png" alt="VAD impact"></div>
"""

        # Transcripciones
        html += """
<h3>2.5 Transcripciones de ejemplo</h3>
<table>
<tr><th>Config</th><th>Ground Truth</th><th>Transcripción</th><th>WER</th></tr>
"""
        for r in resultados_stt:
            if "clips" in r and r["clips"]:
                c = r["clips"][0]
                wer_class = ' class="mejor"' if c["wer"] == 0 else (' class="peor"' if c["wer"] > 0.5 else "")
                html += f"""<tr><td>{r['nombre']}</td><td>{c['ground_truth']}</td>
    <td>{c['transcripcion']}</td><td{wer_class}>{c['wer']:.3f}</td></tr>\n"""
        html += "</table>\n"

        # Vosk chunks
        if vosk and "chunks" in vosk[0]:
            html += """
<h3>2.6 Vosk — Impacto del chunk_size</h3>
<table>
<tr><th>Chunk (frames)</th><th>Tiempo (s)</th><th>WER</th></tr>
"""
            for chunk, datos_c in vosk[0]["chunks"].items():
                html += f"<tr><td>{chunk}</td><td>{datos_c['tiempo_s']}</td><td>{datos_c['wer']}</td></tr>\n"
            html += "</table>\n"

        # Conclusión STT
        html += """
<div class="conclusion">
<h3>Conclusión STT</h3>
<ul>
<li><b>faster-whisper tiny int8 beam=1 es la configuración óptima para la RPi4</b>:
    mejor equilibrio entre WER, latencia y consumo de recursos.</li>
<li><b>Base mejora la precisión</b> pero a costa de mayor RAM y latencia.
    Solo justificado si la tasa de error con tiny es inaceptable.</li>
<li><b>beam_size &gt; 1 no merece la pena</b> en la RPi4: el incremento de latencia
    supera la mejora marginal en WER.</li>
<li><b>float32 vs int8</b>: int8 es más rápido con precisión similar o idéntica.</li>
<li><b>Vosk</b> es más ligero en RAM pero generalmente menos preciso en español.</li>
</ul>
</div>
"""

    # Footer
    html += """
<hr>
<p style="color: #999; font-size: 12px; text-align: center;">
Generado automáticamente por bench_informe.py — Proyecto TurtleBot4 Asistente de Voz</p>
</body>
</html>
"""
    return html


def main():
    print("Generando informe de benchmarks...")

    datos_tts = cargar_json("bench_tts_exhaustivo.json")
    datos_stt = cargar_json("bench_stt_exhaustivo.json")

    if not datos_tts and not datos_stt:
        print("[ERROR] No se encontraron resultados JSON en", RESULTADOS_DIR)
        sys.exit(1)

    # Generar gráficos
    print("\nGráficos:")
    if datos_tts:
        graficos_tts(datos_tts)

    if datos_stt:
        graficos_stt(datos_stt)

    # Generar HTML
    html = generar_html(datos_tts, datos_stt)
    ruta_html = os.path.join(RESULTADOS_DIR, "informe_benchmark.html")
    with open(ruta_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\n  [OK] Informe HTML: {ruta_html}")
    print("\nListo. Abre el HTML en un navegador para ver el informe completo.")


if __name__ == "__main__":
    main()
