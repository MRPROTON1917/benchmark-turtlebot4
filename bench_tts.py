#!/usr/bin/env python3
"""Benchmark TTS en RPi4: pyttsx3 (espeak) vs Piper vs Coqui.

Compara velocidad de síntesis, RTF (Real-Time Factor), consumo de RAM
y genera WAVs para comparar calidad auditiva.

Uso:
    python3 bench_tts.py
    python3 bench_tts.py --quick
    python3 bench_tts.py --models-dir /ruta/a/modelos
"""

import argparse
import datetime
import gc
import json
import os
import platform
import struct
import sys
import threading
import time
import wave

try:
    import psutil
except ImportError:
    print("[ERROR] psutil no instalado. Instalar con: pip install psutil")
    sys.exit(1)

# --- Frases de prueba (respuestas típicas del robot) ---
FRASES = [
    "Entendido, avanzando.",
    "Veo una persona y una silla.",
    "No entiendo, repite por favor.",
    "Navegando hacia la cocina.",
    "Estoy acoplada en la base.",
    "Hola, soy Ana, tu robot asistente.",
    "He detectado tres objetos.",
    "Giro completado.",
    "No puedo hacer eso ahora.",
    "Tiempo agotado, intenta de nuevo.",
]


class MonitorRAM:
    """Monitorea RSS pico del proceso en un hilo daemon."""

    def __init__(self):
        self.pico_rss = 0
        self._corriendo = False
        self._hilo = None

    def iniciar(self):
        self.pico_rss = psutil.Process().memory_info().rss
        self._corriendo = True
        self._hilo = threading.Thread(target=self._muestrear, daemon=True)
        self._hilo.start()

    def _muestrear(self):
        proc = psutil.Process()
        while self._corriendo:
            self.pico_rss = max(self.pico_rss, proc.memory_info().rss)
            time.sleep(0.1)

    def detener(self):
        self._corriendo = False
        if self._hilo:
            self._hilo.join(timeout=1)
        return self.pico_rss


def formatear_mb(bytes_val):
    return round(bytes_val / (1024 * 1024), 1)


def duracion_wav(ruta):
    """Duración de un WAV en segundos."""
    try:
        with wave.open(ruta, 'rb') as wf:
            return wf.getnframes() / wf.getframerate()
    except Exception:
        return 0.0


def benchmark_pyttsx3(frases, output_dir):
    """Benchmark de pyttsx3 (espeak)."""
    try:
        import pyttsx3
    except ImportError:
        print("  [SKIP] pyttsx3 no instalado. pip install pyttsx3")
        return None

    print("  Motor: pyttsx3 (espeak)")
    resultado = {"motor": "pyttsx3 (espeak)", "config": "rate=160, spanish"}

    # Cargar motor
    monitor = MonitorRAM()
    monitor.iniciar()
    proc = psutil.Process()
    proc.cpu_percent()

    t0 = time.perf_counter()
    engine = pyttsx3.init()
    engine.setProperty('rate', 160)

    # Buscar voz en español
    voz_usada = "default"
    for voz in engine.getProperty('voices'):
        if 'spanish' in voz.name.lower() or 'es' in voz.id.lower():
            engine.setProperty('voice', voz.id)
            voz_usada = voz.name
            break

    t_carga = time.perf_counter() - t0
    ram_carga = monitor.detener()

    resultado["tiempo_carga_s"] = round(t_carga, 2)
    resultado["ram_carga_mb"] = formatear_mb(ram_carga)
    resultado["voz"] = voz_usada
    print(f"  Cargado en {t_carga:.1f}s | RAM: {formatear_mb(ram_carga)} MB | Voz: {voz_usada}")

    # Sintetizar cada frase
    resultado["frases"] = []
    subdir = os.path.join(output_dir, "pyttsx3")
    os.makedirs(subdir, exist_ok=True)

    for i, frase in enumerate(frases):
        wav_path = os.path.join(subdir, f"frase_{i:02d}.wav")

        monitor = MonitorRAM()
        monitor.iniciar()
        proc.cpu_percent()

        t0 = time.perf_counter()
        engine.save_to_file(frase, wav_path)
        engine.runAndWait()
        t_sint = time.perf_counter() - t0

        cpu_pct = proc.cpu_percent()
        ram_pico = monitor.detener()

        dur = duracion_wav(wav_path)
        rtf = t_sint / dur if dur > 0 else 0

        dato = {
            "frase": frase,
            "tiempo_sintesis_s": round(t_sint, 3),
            "duracion_audio_s": round(dur, 2),
            "rtf": round(rtf, 3),
            "ram_pico_mb": formatear_mb(ram_pico),
            "cpu_pct": round(cpu_pct, 1),
            "wav_path": wav_path,
        }
        resultado["frases"].append(dato)
        print(f"    [{i+1}/{len(frases)}] \"{frase[:40]}\" | {t_sint:.2f}s | RTF={rtf:.2f}")

    # Promedios
    datos = resultado["frases"]
    if datos:
        resultado["promedios"] = {
            "tiempo_sintesis_s": round(sum(d["tiempo_sintesis_s"] for d in datos) / len(datos), 3),
            "rtf": round(sum(d["rtf"] for d in datos) / len(datos), 3),
            "ram_pico_mb": max(d["ram_pico_mb"] for d in datos),
            "cpu_pct": round(sum(d["cpu_pct"] for d in datos) / len(datos), 1),
        }

    del engine
    gc.collect()
    return resultado


def benchmark_piper(frases, output_dir, models_dir):
    """Benchmark de Piper TTS."""
    try:
        from piper import PiperVoice
    except ImportError:
        print("  [SKIP] piper-tts no instalado. pip install piper-tts")
        return None

    # Buscar modelo Piper
    piper_dir = os.path.join(models_dir, "piper")
    modelo_onnx = None

    if os.path.isdir(piper_dir):
        for f in os.listdir(piper_dir):
            if f.endswith(".onnx") and not f.endswith(".onnx.json"):
                modelo_onnx = os.path.join(piper_dir, f)
                break

    if not modelo_onnx:
        print(f"  [SKIP] Modelo Piper no encontrado en: {piper_dir}")
        print("         Descargar es_ES-davefx-medium.onnx según README.md")
        return None

    print(f"  Motor: Piper ({os.path.basename(modelo_onnx)})")
    resultado = {"motor": "piper", "config": os.path.basename(modelo_onnx)}

    # Cargar modelo
    monitor = MonitorRAM()
    monitor.iniciar()
    proc = psutil.Process()
    proc.cpu_percent()

    t0 = time.perf_counter()
    voice = PiperVoice.load(modelo_onnx)
    t_carga = time.perf_counter() - t0
    ram_carga = monitor.detener()

    resultado["tiempo_carga_s"] = round(t_carga, 2)
    resultado["ram_carga_mb"] = formatear_mb(ram_carga)
    print(f"  Cargado en {t_carga:.1f}s | RAM: {formatear_mb(ram_carga)} MB")

    # Sintetizar cada frase
    resultado["frases"] = []
    subdir = os.path.join(output_dir, "piper")
    os.makedirs(subdir, exist_ok=True)

    for i, frase in enumerate(frases):
        wav_path = os.path.join(subdir, f"frase_{i:02d}.wav")

        monitor = MonitorRAM()
        monitor.iniciar()
        proc.cpu_percent()

        t0 = time.perf_counter()
        with wave.open(wav_path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(voice.config.sample_rate)
            voice.synthesize(frase, wf)
        t_sint = time.perf_counter() - t0

        cpu_pct = proc.cpu_percent()
        ram_pico = monitor.detener()

        dur = duracion_wav(wav_path)
        rtf = t_sint / dur if dur > 0 else 0

        dato = {
            "frase": frase,
            "tiempo_sintesis_s": round(t_sint, 3),
            "duracion_audio_s": round(dur, 2),
            "rtf": round(rtf, 3),
            "ram_pico_mb": formatear_mb(ram_pico),
            "cpu_pct": round(cpu_pct, 1),
            "wav_path": wav_path,
        }
        resultado["frases"].append(dato)
        print(f"    [{i+1}/{len(frases)}] \"{frase[:40]}\" | {t_sint:.2f}s | RTF={rtf:.2f}")

    # Promedios
    datos = resultado["frases"]
    if datos:
        resultado["promedios"] = {
            "tiempo_sintesis_s": round(sum(d["tiempo_sintesis_s"] for d in datos) / len(datos), 3),
            "rtf": round(sum(d["rtf"] for d in datos) / len(datos), 3),
            "ram_pico_mb": max(d["ram_pico_mb"] for d in datos),
            "cpu_pct": round(sum(d["cpu_pct"] for d in datos) / len(datos), 1),
        }

    del voice
    gc.collect()
    return resultado


def benchmark_coqui(frases, output_dir):
    """Benchmark de Coqui TTS."""
    try:
        from TTS.api import TTS
    except ImportError:
        print("  [SKIP] Coqui TTS no instalado. pip install TTS")
        print("         NOTA: Requiere PyTorch (~800 MB). Puede ser pesado para RPi4.")
        return None

    print("  Motor: Coqui TTS (tts_models/es/css10/vits)")
    resultado = {"motor": "coqui", "config": "tts_models/es/css10/vits"}

    # Cargar modelo
    monitor = MonitorRAM()
    monitor.iniciar()
    proc = psutil.Process()
    proc.cpu_percent()

    t0 = time.perf_counter()
    try:
        tts = TTS(model_name="tts_models/es/css10/vits", progress_bar=False)
    except Exception as e:
        monitor.detener()
        print(f"  [ERROR] No se pudo cargar Coqui: {e}")
        return None

    t_carga = time.perf_counter() - t0
    ram_carga = monitor.detener()

    resultado["tiempo_carga_s"] = round(t_carga, 2)
    resultado["ram_carga_mb"] = formatear_mb(ram_carga)
    print(f"  Cargado en {t_carga:.1f}s | RAM: {formatear_mb(ram_carga)} MB")

    # Sintetizar cada frase
    resultado["frases"] = []
    subdir = os.path.join(output_dir, "coqui")
    os.makedirs(subdir, exist_ok=True)

    for i, frase in enumerate(frases):
        wav_path = os.path.join(subdir, f"frase_{i:02d}.wav")

        monitor = MonitorRAM()
        monitor.iniciar()
        proc.cpu_percent()

        t0 = time.perf_counter()
        try:
            tts.tts_to_file(text=frase, file_path=wav_path)
        except Exception as e:
            monitor.detener()
            print(f"    [{i+1}/{len(frases)}] [ERROR] {e}")
            resultado["frases"].append({"frase": frase, "error": str(e)})
            continue

        t_sint = time.perf_counter() - t0
        cpu_pct = proc.cpu_percent()
        ram_pico = monitor.detener()

        dur = duracion_wav(wav_path)
        rtf = t_sint / dur if dur > 0 else 0

        dato = {
            "frase": frase,
            "tiempo_sintesis_s": round(t_sint, 3),
            "duracion_audio_s": round(dur, 2),
            "rtf": round(rtf, 3),
            "ram_pico_mb": formatear_mb(ram_pico),
            "cpu_pct": round(cpu_pct, 1),
            "wav_path": wav_path,
        }
        resultado["frases"].append(dato)
        print(f"    [{i+1}/{len(frases)}] \"{frase[:40]}\" | {t_sint:.2f}s | RTF={rtf:.2f}")

    # Promedios
    datos = [d for d in resultado["frases"] if "error" not in d]
    if datos:
        resultado["promedios"] = {
            "tiempo_sintesis_s": round(sum(d["tiempo_sintesis_s"] for d in datos) / len(datos), 3),
            "rtf": round(sum(d["rtf"] for d in datos) / len(datos), 3),
            "ram_pico_mb": max(d["ram_pico_mb"] for d in datos),
            "cpu_pct": round(sum(d["cpu_pct"] for d in datos) / len(datos), 1),
        }

    del tts
    gc.collect()
    return resultado


def imprimir_tabla(resultados):
    """Imprime tabla resumen formateada."""
    print("\n" + "=" * 85)
    print("RESUMEN COMPARATIVO TTS")
    print("=" * 85)

    encabezados = ["Motor", "Carga(s)", "RAM(MB)", "Síntesis(s)", "RTF", "CPU%"]
    filas = []

    for r in resultados:
        if r is None:
            continue
        p = r.get("promedios", {})
        filas.append([
            r["motor"],
            r["tiempo_carga_s"],
            p.get("ram_pico_mb", r["ram_carga_mb"]),
            p.get("tiempo_sintesis_s", "N/A"),
            p.get("rtf", "N/A"),
            p.get("cpu_pct", "N/A"),
        ])

    if not filas:
        print("  No hay resultados disponibles.")
        return

    anchos = [max(len(str(f[i])) for f in [encabezados] + filas) for i in range(len(encabezados))]
    fmt = " | ".join(f"{{:<{a}}}" for a in anchos)

    print(fmt.format(*encabezados))
    print("-+-".join("-" * a for a in anchos))
    for fila in filas:
        print(fmt.format(*[str(c) for c in fila]))

    print()
    print("RTF = Real-Time Factor (< 1.0 = más rápido que tiempo real)")
    print("Los WAVs generados están en resultados/tts_*/frase_*.wav para comparar calidad.")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark TTS en RPi4: pyttsx3 vs Piper vs Coqui"
    )
    parser.add_argument("--quick", action="store_true",
                        help="Modo rápido (3 frases)")
    parser.add_argument("--models-dir",
                        default=os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "models"),
                        help="Directorio de modelos")
    parser.add_argument("--output",
                        default=os.path.join(os.path.dirname(__file__), "resultados", "bench_tts.json"),
                        help="Archivo de salida JSON")
    args = parser.parse_args()

    models_dir = os.path.abspath(args.models_dir)
    frases = FRASES[:3] if args.quick else FRASES
    output_dir = os.path.join(os.path.dirname(args.output))

    print("=" * 60)
    print("BENCHMARK TTS — RPi4")
    print("=" * 60)
    print(f"Frases: {len(frases)} | Modo: {'rápido' if args.quick else 'completo'}")
    print()

    resultados = []

    print("\n--- pyttsx3 (espeak) ---")
    resultados.append(benchmark_pyttsx3(frases, output_dir))

    print("\n--- Piper ---")
    resultados.append(benchmark_piper(frases, output_dir, models_dir))

    print("\n--- Coqui TTS ---")
    resultados.append(benchmark_coqui(frases, output_dir))

    imprimir_tabla(resultados)

    # Guardar JSON
    mem = psutil.virtual_memory()
    salida = {
        "timestamp": datetime.datetime.now().isoformat(),
        "hardware": {
            "plataforma": platform.machine(),
            "cpu_cores": psutil.cpu_count(logical=True),
            "ram_total_mb": formatear_mb(mem.total),
        },
        "modo": "quick" if args.quick else "completo",
        "num_frases": len(frases),
        "resultados": [r for r in resultados if r is not None],
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)

    print(f"Resultados guardados en: {args.output}")


if __name__ == "__main__":
    main()
