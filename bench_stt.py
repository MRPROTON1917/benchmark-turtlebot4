#!/usr/bin/env python3
"""Benchmark STT en RPi4: faster-whisper vs Vosk.

Compara velocidad, precisión (WER) y consumo de recursos para
transcripción de comandos de voz en español.

Uso:
    python3 bench_stt.py --generar-audio   # primero: crear WAVs de prueba
    python3 bench_stt.py                    # ejecutar benchmark
    python3 bench_stt.py --quick            # modo rápido (3 clips)
    python3 bench_stt.py --grabar           # grabar audio desde micrófono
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
import unicodedata
import wave

try:
    import psutil
except ImportError:
    print("[ERROR] psutil no instalado. Instalar con: pip install psutil")
    sys.exit(1)

try:
    import numpy as np
except ImportError:
    print("[ERROR] numpy no instalado. Instalar con: pip install numpy")
    sys.exit(1)

# --- Frases de prueba (ground truth) ---
FRASES = [
    "ana avanza hacia adelante",
    "gira a la izquierda",
    "qué ves delante de ti",
    "llévame a la cocina",
    "para el robot",
    "ana cómo te llamas",
    "desacoplar del muelle",
    "buscar un objeto",
    "tomar una foto",
    "volver a la base",
]

SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2  # 16-bit
CHANNELS = 1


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


def normalizar_texto(texto):
    """Normaliza texto para comparar WER: minúsculas, sin acentos, sin puntuación."""
    texto = texto.lower().strip()
    # Quitar acentos
    texto = unicodedata.normalize('NFD', texto)
    texto = ''.join(c for c in texto if unicodedata.category(c) != 'Mn')
    # Quitar puntuación
    texto = ''.join(c for c in texto if c.isalnum() or c.isspace())
    # Normalizar espacios
    texto = ' '.join(texto.split())
    return texto


def calcular_wer(referencia, hipotesis):
    """Calcula Word Error Rate con distancia de edición a nivel de palabra."""
    ref = normalizar_texto(referencia).split()
    hyp = normalizar_texto(hipotesis).split()

    if len(ref) == 0:
        return 1.0 if len(hyp) > 0 else 0.0

    # Matriz de distancia de edición
    d = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        d[i][0] = i
    for j in range(len(hyp) + 1):
        d[0][j] = j

    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            costo = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1,      # eliminación
                d[i][j - 1] + 1,      # inserción
                d[i - 1][j - 1] + costo,  # sustitución
            )

    return d[len(ref)][len(hyp)] / len(ref)


def generar_audio_pyttsx3(audio_dir):
    """Genera WAVs de prueba usando pyttsx3 (espeak)."""
    try:
        import pyttsx3
    except ImportError:
        print("[ERROR] pyttsx3 no instalado. Instalar con: pip install pyttsx3")
        return False

    print("Generando audio de prueba con pyttsx3/espeak...")
    os.makedirs(audio_dir, exist_ok=True)

    engine = pyttsx3.init()
    engine.setProperty('rate', 160)

    # Buscar voz en español
    for voz in engine.getProperty('voices'):
        if 'spanish' in voz.name.lower() or 'es' in voz.id.lower():
            engine.setProperty('voice', voz.id)
            print(f"  Voz seleccionada: {voz.name}")
            break

    for i, frase in enumerate(FRASES):
        ruta = os.path.join(audio_dir, f"frase_{i:02d}.wav")
        print(f"  [{i+1}/{len(FRASES)}] \"{frase}\" → {os.path.basename(ruta)}")
        engine.save_to_file(frase, ruta)
        engine.runAndWait()

        # Verificar y convertir a 16kHz mono si es necesario
        if os.path.exists(ruta):
            convertir_wav_16k(ruta)
        else:
            print(f"    [WARN] No se generó el archivo")

    print(f"\nAudio generado en: {audio_dir}")
    return True


def grabar_audio(audio_dir):
    """Graba frases desde el micrófono usando arecord."""
    import subprocess

    os.makedirs(audio_dir, exist_ok=True)

    print("Grabación de frases de prueba desde micrófono")
    print("Presiona ENTER para empezar a grabar cada frase (3 segundos).\n")

    for i, frase in enumerate(FRASES):
        ruta = os.path.join(audio_dir, f"frase_{i:02d}.wav")
        print(f"  [{i+1}/{len(FRASES)}] Di: \"{frase}\"")
        input("  Presiona ENTER para grabar...")

        try:
            subprocess.run([
                "arecord", "-D", "default", "-f", "S16_LE",
                "-r", str(SAMPLE_RATE), "-c", "1",
                "-d", "3", ruta,
            ], check=True, capture_output=True)
            print(f"    Guardado: {os.path.basename(ruta)}")
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"    [ERROR] {e}")

    print(f"\nAudio grabado en: {audio_dir}")


def convertir_wav_16k(ruta):
    """Convierte WAV a 16kHz mono 16-bit si es necesario."""
    try:
        with wave.open(ruta, 'rb') as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            if rate == SAMPLE_RATE and channels == CHANNELS:
                return  # ya está en formato correcto
    except Exception:
        return

    # Usar sox o ffmpeg para convertir
    import subprocess
    ruta_tmp = ruta + ".tmp.wav"
    try:
        subprocess.run([
            "sox", ruta, "-r", str(SAMPLE_RATE), "-c", "1", "-b", "16", ruta_tmp
        ], check=True, capture_output=True)
        os.replace(ruta_tmp, ruta)
    except FileNotFoundError:
        try:
            subprocess.run([
                "ffmpeg", "-y", "-i", ruta,
                "-ar", str(SAMPLE_RATE), "-ac", "1", "-sample_fmt", "s16",
                ruta_tmp
            ], check=True, capture_output=True)
            os.replace(ruta_tmp, ruta)
        except FileNotFoundError:
            pass  # dejar como está


def cargar_wav(ruta):
    """Carga un WAV como numpy float32 array."""
    with wave.open(ruta, 'rb') as wf:
        frames = wf.readframes(wf.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return audio


def cargar_wav_bytes(ruta):
    """Carga un WAV como bytes raw (para Vosk)."""
    with wave.open(ruta, 'rb') as wf:
        return wf.readframes(wf.getnframes())


def duracion_wav(ruta):
    """Duración de un WAV en segundos."""
    with wave.open(ruta, 'rb') as wf:
        return wf.getnframes() / wf.getframerate()


def benchmark_whisper(archivos_wav, ground_truths):
    """Benchmark de faster-whisper."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("  [SKIP] faster-whisper no instalado. pip install faster-whisper")
        return None

    print("  Motor: faster-whisper (tiny, int8)")
    resultado = {"motor": "faster-whisper", "config": "tiny, int8, beam_size=1"}

    # Cargar modelo
    monitor = MonitorRAM()
    monitor.iniciar()
    proc = psutil.Process()
    proc.cpu_percent()

    t0 = time.perf_counter()
    modelo = WhisperModel("tiny", device="cpu", compute_type="int8")
    t_carga = time.perf_counter() - t0
    ram_carga = monitor.detener()

    resultado["tiempo_carga_s"] = round(t_carga, 2)
    resultado["ram_carga_mb"] = formatear_mb(ram_carga)
    print(f"  Cargado en {t_carga:.1f}s | RAM: {formatear_mb(ram_carga)} MB")

    # Transcribir cada clip
    resultado["clips"] = []

    for wav_path, truth in zip(archivos_wav, ground_truths):
        nombre = os.path.basename(wav_path)
        audio = cargar_wav(wav_path)
        dur = duracion_wav(wav_path)

        monitor = MonitorRAM()
        monitor.iniciar()
        proc.cpu_percent()

        t0 = time.perf_counter()
        segmentos, _ = modelo.transcribe(audio, language="es", beam_size=1, best_of=1)
        texto = " ".join(s.text.strip() for s in segmentos)
        t_trans = time.perf_counter() - t0

        cpu_pct = proc.cpu_percent()
        ram_pico = monitor.detener()

        wer_val = calcular_wer(truth, texto)

        dato = {
            "archivo": nombre,
            "duracion_audio_s": round(dur, 2),
            "ground_truth": truth,
            "transcripcion": texto,
            "wer": round(wer_val, 3),
            "tiempo_transcripcion_s": round(t_trans, 3),
            "rtf": round(t_trans / dur, 3) if dur > 0 else 0,
            "ram_pico_mb": formatear_mb(ram_pico),
            "cpu_pct": round(cpu_pct, 1),
        }
        resultado["clips"].append(dato)
        print(f"    {nombre}: \"{texto[:50]}\" | WER={wer_val:.2f} | {t_trans:.2f}s")

    # Promedios
    clips = resultado["clips"]
    if clips:
        resultado["promedios"] = {
            "wer": round(sum(c["wer"] for c in clips) / len(clips), 3),
            "tiempo_transcripcion_s": round(sum(c["tiempo_transcripcion_s"] for c in clips) / len(clips), 3),
            "rtf": round(sum(c["rtf"] for c in clips) / len(clips), 3),
            "ram_pico_mb": max(c["ram_pico_mb"] for c in clips),
            "cpu_pct": round(sum(c["cpu_pct"] for c in clips) / len(clips), 1),
        }

    del modelo
    gc.collect()
    return resultado


def benchmark_vosk(archivos_wav, ground_truths, models_dir):
    """Benchmark de Vosk."""
    try:
        from vosk import Model, KaldiRecognizer
    except ImportError:
        print("  [SKIP] vosk no instalado. pip install vosk")
        return None

    # Buscar modelo Vosk
    vosk_dir = os.path.join(models_dir, "vosk-model-small-es-0.42")
    if not os.path.isdir(vosk_dir):
        # Buscar alternativas
        for nombre in os.listdir(models_dir):
            if nombre.startswith("vosk-model") and "es" in nombre:
                vosk_dir = os.path.join(models_dir, nombre)
                break
        else:
            print(f"  [SKIP] Modelo Vosk no encontrado en: {models_dir}")
            print(f"         Descargar: vosk-model-small-es-0.42")
            return None

    print(f"  Motor: Vosk ({os.path.basename(vosk_dir)})")
    resultado = {"motor": "vosk", "config": os.path.basename(vosk_dir)}

    # Cargar modelo
    monitor = MonitorRAM()
    monitor.iniciar()
    proc = psutil.Process()
    proc.cpu_percent()

    t0 = time.perf_counter()
    modelo = Model(vosk_dir)
    t_carga = time.perf_counter() - t0
    ram_carga = monitor.detener()

    resultado["tiempo_carga_s"] = round(t_carga, 2)
    resultado["ram_carga_mb"] = formatear_mb(ram_carga)
    print(f"  Cargado en {t_carga:.1f}s | RAM: {formatear_mb(ram_carga)} MB")

    # Transcribir cada clip
    resultado["clips"] = []

    for wav_path, truth in zip(archivos_wav, ground_truths):
        nombre = os.path.basename(wav_path)
        dur = duracion_wav(wav_path)

        monitor = MonitorRAM()
        monitor.iniciar()
        proc.cpu_percent()

        t0 = time.perf_counter()
        rec = KaldiRecognizer(modelo, SAMPLE_RATE)

        with wave.open(wav_path, 'rb') as wf:
            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                rec.AcceptWaveform(data)

        res = json.loads(rec.FinalResult())
        texto = res.get("text", "")
        t_trans = time.perf_counter() - t0

        cpu_pct = proc.cpu_percent()
        ram_pico = monitor.detener()

        wer_val = calcular_wer(truth, texto)

        dato = {
            "archivo": nombre,
            "duracion_audio_s": round(dur, 2),
            "ground_truth": truth,
            "transcripcion": texto,
            "wer": round(wer_val, 3),
            "tiempo_transcripcion_s": round(t_trans, 3),
            "rtf": round(t_trans / dur, 3) if dur > 0 else 0,
            "ram_pico_mb": formatear_mb(ram_pico),
            "cpu_pct": round(cpu_pct, 1),
        }
        resultado["clips"].append(dato)
        print(f"    {nombre}: \"{texto[:50]}\" | WER={wer_val:.2f} | {t_trans:.2f}s")

    # Promedios
    clips = resultado["clips"]
    if clips:
        resultado["promedios"] = {
            "wer": round(sum(c["wer"] for c in clips) / len(clips), 3),
            "tiempo_transcripcion_s": round(sum(c["tiempo_transcripcion_s"] for c in clips) / len(clips), 3),
            "rtf": round(sum(c["rtf"] for c in clips) / len(clips), 3),
            "ram_pico_mb": max(c["ram_pico_mb"] for c in clips),
            "cpu_pct": round(sum(c["cpu_pct"] for c in clips) / len(clips), 1),
        }

    del modelo
    gc.collect()
    return resultado


def imprimir_tabla(resultados):
    """Imprime tabla resumen formateada."""
    print("\n" + "=" * 85)
    print("RESUMEN COMPARATIVO STT")
    print("=" * 85)

    encabezados = ["Motor", "Carga(s)", "RAM(MB)", "WER", "Tiempo(s)", "RTF", "CPU%"]
    filas = []

    for r in resultados:
        if r is None:
            continue
        p = r.get("promedios", {})
        filas.append([
            r["motor"],
            r["tiempo_carga_s"],
            p.get("ram_pico_mb", r["ram_carga_mb"]),
            p.get("wer", "N/A"),
            p.get("tiempo_transcripcion_s", "N/A"),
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

    # Comparar transcripciones
    print("TRANSCRIPCIONES DE EJEMPLO (primera frase):")
    print("-" * 60)
    for r in resultados:
        if r and r["clips"]:
            c = r["clips"][0]
            print(f"  Ref:  \"{c['ground_truth']}\"")
            print(f"  {r['motor']:15s}: \"{c['transcripcion']}\" (WER={c['wer']:.2f})")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark STT en RPi4: faster-whisper vs Vosk"
    )
    parser.add_argument("--quick", action="store_true",
                        help="Modo rápido (3 clips)")
    parser.add_argument("--models-dir",
                        default=os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "models"),
                        help="Directorio de modelos")
    parser.add_argument("--audio-dir",
                        default=os.path.join(os.path.dirname(__file__), "audio_tests"),
                        help="Directorio con WAVs de prueba")
    parser.add_argument("--output",
                        default=os.path.join(os.path.dirname(__file__), "resultados", "bench_stt.json"),
                        help="Archivo de salida JSON")
    parser.add_argument("--generar-audio", action="store_true",
                        help="Generar WAVs de prueba con pyttsx3")
    parser.add_argument("--grabar", action="store_true",
                        help="Grabar WAVs de prueba desde micrófono")
    args = parser.parse_args()

    models_dir = os.path.abspath(args.models_dir)
    audio_dir = os.path.abspath(args.audio_dir)

    # Modo generación de audio
    if args.generar_audio:
        generar_audio_pyttsx3(audio_dir)
        return

    if args.grabar:
        grabar_audio(audio_dir)
        return

    # Buscar WAVs de prueba
    archivos_wav = sorted([
        os.path.join(audio_dir, f)
        for f in os.listdir(audio_dir)
        if f.endswith(".wav")
    ]) if os.path.isdir(audio_dir) else []

    if not archivos_wav:
        print("[ERROR] No se encontraron WAVs de prueba.")
        print(f"  Generar con: python3 {__file__} --generar-audio")
        print(f"  O grabar con: python3 {__file__} --grabar")
        sys.exit(1)

    # Emparejar con ground truths
    n_clips = min(len(archivos_wav), len(FRASES))
    if args.quick:
        n_clips = min(3, n_clips)

    archivos_wav = archivos_wav[:n_clips]
    ground_truths = FRASES[:n_clips]

    print("=" * 60)
    print("BENCHMARK STT — RPi4")
    print("=" * 60)
    print(f"Clips: {len(archivos_wav)} | Modo: {'rápido' if args.quick else 'completo'}")
    print(f"Audio en: {audio_dir}")
    print()

    resultados = []

    print("\n--- faster-whisper ---")
    resultados.append(benchmark_whisper(archivos_wav, ground_truths))

    print("\n--- Vosk ---")
    resultados.append(benchmark_vosk(archivos_wav, ground_truths, models_dir))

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
        "num_clips": len(archivos_wav),
        "resultados": [r for r in resultados if r is not None],
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)

    print(f"Resultados guardados en: {args.output}")


if __name__ == "__main__":
    main()
