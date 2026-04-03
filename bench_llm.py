#!/usr/bin/env python3
"""Benchmark LLM en RPi4: Qwen2.5-0.5B vs TinyLlama-1.1B vs Phi-2.

Todos los modelos via llama-cpp-python (GGUF). Mide tiempo de carga,
tokens/s, latencia primer token, RAM pico y CPU%.

Uso:
    python3 bench_llm.py
    python3 bench_llm.py --quick
    python3 bench_llm.py --models-dir /ruta/a/modelos
"""

import argparse
import datetime
import gc
import json
import os
import platform
import sys
import threading
import time

try:
    import psutil
except ImportError:
    print("[ERROR] psutil no instalado. Instalar con: pip install psutil")
    sys.exit(1)

try:
    from llama_cpp import Llama
except ImportError:
    print("[ERROR] llama-cpp-python no instalado. Instalar con: pip install llama-cpp-python")
    sys.exit(1)

# --- Configuración (idéntica a producción) ---
N_CTX = 256
N_THREADS = 2
N_GPU_LAYERS = 0
N_BATCH = 512
MAX_TOKENS = 80
TEMPERATURE = 0.1
TOP_P = 0.9
TOP_K = 40
REPEAT_PENALTY = 1.1
SYSTEM_PROMPT = "Eres Ana, un robot asistente. Responde SOLO en español, maximo 5 palabras."

# RAM mínima libre para intentar cargar un modelo (MB)
RAM_MINIMA_MB = 500

PROMPTS = [
    "qué hora es",
    "cómo te llamas",
    "cuántos objetos ves",
    "llévame a la cocina",
    "qué hay delante de ti",
    "cuál es tu función",
    "dime un chiste corto",
    "qué tiempo hace hoy",
    "quién te creó",
    "estoy perdido ayúdame",
]

MODELOS = [
    {
        "nombre": "Qwen2.5-0.5B (Q5_K_M)",
        "archivo": "qwen2.5-0.5b-instruct-q5_k_m.gguf",
        "tipo": "chat",
    },
    {
        "nombre": "TinyLlama-1.1B (Q4_K_M)",
        "archivo": "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        "tipo": "chat",
    },
    {
        "nombre": "Phi-2 2.7B (Q4_K_M)",
        "archivo": "phi-2.Q4_K_M.gguf",
        "tipo": "completion",  # Phi-2 no es chat-tuned
    },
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


def ram_disponible_mb():
    """Retorna RAM disponible en MB."""
    return psutil.virtual_memory().available / (1024 * 1024)


def formatear_mb(bytes_val):
    """Convierte bytes a MB con 1 decimal."""
    return round(bytes_val / (1024 * 1024), 1)


def info_hardware():
    """Recopila información del hardware."""
    mem = psutil.virtual_memory()
    return {
        "plataforma": platform.machine(),
        "cpu_cores": psutil.cpu_count(logical=True),
        "ram_total_mb": formatear_mb(mem.total),
        "ram_disponible_mb": formatear_mb(mem.available),
        "sistema": platform.platform(),
    }


def benchmark_modelo(modelo_info, models_dir, prompts):
    """Ejecuta benchmark completo para un modelo LLM."""
    ruta = os.path.join(models_dir, modelo_info["archivo"])

    if not os.path.exists(ruta):
        print(f"  [SKIP] Archivo no encontrado: {ruta}")
        print(f"         Descargar según instrucciones en README.md")
        return None

    # Verificar RAM disponible
    tam_archivo_mb = os.path.getsize(ruta) / (1024 * 1024)
    ram_libre = ram_disponible_mb()
    ram_necesaria = tam_archivo_mb + RAM_MINIMA_MB

    if ram_libre < ram_necesaria:
        print(f"  [SKIP] RAM insuficiente: {ram_libre:.0f} MB libre, "
              f"necesita ~{ram_necesaria:.0f} MB (archivo={tam_archivo_mb:.0f} MB + {RAM_MINIMA_MB} MB overhead)")
        return None

    print(f"  Archivo: {modelo_info['archivo']} ({tam_archivo_mb:.0f} MB)")
    print(f"  RAM libre: {ram_libre:.0f} MB")

    resultado = {
        "modelo": modelo_info["nombre"],
        "archivo": modelo_info["archivo"],
        "archivo_mb": round(tam_archivo_mb, 1),
        "tipo": modelo_info["tipo"],
    }

    # --- Cargar modelo ---
    print("  Cargando modelo...")
    monitor = MonitorRAM()
    monitor.iniciar()
    proc = psutil.Process()
    proc.cpu_percent()  # inicializar medición

    t0 = time.perf_counter()
    try:
        llm = Llama(
            model_path=ruta,
            n_ctx=N_CTX,
            n_threads=N_THREADS,
            n_gpu_layers=N_GPU_LAYERS,
            n_batch=N_BATCH,
            verbose=False,
        )
    except Exception as e:
        monitor.detener()
        print(f"  [ERROR] No se pudo cargar: {e}")
        return None

    t_carga = time.perf_counter() - t0
    ram_carga = monitor.detener()

    resultado["tiempo_carga_s"] = round(t_carga, 2)
    resultado["ram_carga_mb"] = formatear_mb(ram_carga)
    print(f"  Cargado en {t_carga:.1f}s | RAM: {formatear_mb(ram_carga)} MB")

    # --- Inferencia ---
    resultado["prompts"] = []

    for i, prompt in enumerate(prompts):
        print(f"  Prompt {i+1}/{len(prompts)}: \"{prompt}\"")

        monitor = MonitorRAM()
        monitor.iniciar()
        proc.cpu_percent()  # reset

        try:
            t0 = time.perf_counter()

            if modelo_info["tipo"] == "chat":
                respuesta = llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    top_k=TOP_K,
                    repeat_penalty=REPEAT_PENALTY,
                )
                t_total = time.perf_counter() - t0
                texto = respuesta["choices"][0]["message"]["content"].strip()
                tokens_gen = respuesta.get("usage", {}).get("completion_tokens", 0)
            else:
                # Phi-2 usa formato Instruct
                prompt_completo = (
                    f"Instruct: {SYSTEM_PROMPT}\n"
                    f"Pregunta: {prompt}\n"
                    f"Output:"
                )
                respuesta = llm.create_completion(
                    prompt=prompt_completo,
                    max_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    top_k=TOP_K,
                    repeat_penalty=REPEAT_PENALTY,
                    stop=["\n\n", "Instruct:", "Pregunta:"],
                )
                t_total = time.perf_counter() - t0
                texto = respuesta["choices"][0]["text"].strip()
                tokens_gen = respuesta.get("usage", {}).get("completion_tokens", 0)

            cpu_pct = proc.cpu_percent()
            ram_pico = monitor.detener()

            # Medir latencia primer token con streaming
            t0_stream = time.perf_counter()
            t_primer_token = None

            if modelo_info["tipo"] == "chat":
                for chunk in llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=5,
                    temperature=TEMPERATURE,
                    stream=True,
                ):
                    if chunk["choices"][0].get("delta", {}).get("content"):
                        t_primer_token = time.perf_counter() - t0_stream
                        break
            else:
                for chunk in llm.create_completion(
                    prompt=f"Instruct: {SYSTEM_PROMPT}\nPregunta: {prompt}\nOutput:",
                    max_tokens=5,
                    temperature=TEMPERATURE,
                    stream=True,
                ):
                    if chunk["choices"][0].get("text", "").strip():
                        t_primer_token = time.perf_counter() - t0_stream
                        break

            if t_primer_token is None:
                t_primer_token = t_total

            tps = tokens_gen / t_total if t_total > 0 and tokens_gen > 0 else 0

            dato = {
                "prompt": prompt,
                "respuesta": texto,
                "tokens_generados": tokens_gen,
                "tiempo_total_s": round(t_total, 3),
                "latencia_primer_token_s": round(t_primer_token, 3),
                "tokens_por_segundo": round(tps, 2),
                "ram_pico_mb": formatear_mb(ram_pico),
                "cpu_pct": round(cpu_pct, 1),
            }
            resultado["prompts"].append(dato)
            print(f"    → \"{texto[:60]}\" | {tps:.1f} tok/s | {t_total:.1f}s")

        except Exception as e:
            monitor.detener()
            print(f"    [ERROR] {e}")
            resultado["prompts"].append({
                "prompt": prompt,
                "error": str(e),
            })

    # Calcular promedios
    validos = [p for p in resultado["prompts"] if "error" not in p]
    if validos:
        resultado["promedios"] = {
            "tiempo_total_s": round(sum(p["tiempo_total_s"] for p in validos) / len(validos), 3),
            "latencia_primer_token_s": round(sum(p["latencia_primer_token_s"] for p in validos) / len(validos), 3),
            "tokens_por_segundo": round(sum(p["tokens_por_segundo"] for p in validos) / len(validos), 2),
            "ram_pico_mb": max(p["ram_pico_mb"] for p in validos),
            "cpu_pct": round(sum(p["cpu_pct"] for p in validos) / len(validos), 1),
        }

    # Liberar modelo
    del llm
    gc.collect()
    time.sleep(1)  # esperar a que se libere RAM

    return resultado


def imprimir_tabla(resultados):
    """Imprime tabla resumen formateada."""
    print("\n" + "=" * 85)
    print("RESUMEN COMPARATIVO LLM")
    print("=" * 85)

    encabezados = ["Modelo", "Carga(s)", "RAM(MB)", "Tok/s", "1erTok(s)", "TiempoGen(s)", "CPU%"]
    filas = []

    for r in resultados:
        if r is None:
            continue
        p = r.get("promedios", {})
        filas.append([
            r["modelo"][:30],
            r["tiempo_carga_s"],
            r.get("promedios", {}).get("ram_pico_mb", r["ram_carga_mb"]),
            p.get("tokens_por_segundo", "N/A"),
            p.get("latencia_primer_token_s", "N/A"),
            p.get("tiempo_total_s", "N/A"),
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

    # Mostrar respuestas de ejemplo
    print("RESPUESTAS DE EJEMPLO (primer prompt):")
    print("-" * 60)
    for r in resultados:
        if r and r["prompts"] and "error" not in r["prompts"][0]:
            print(f"  {r['modelo'][:30]}: \"{r['prompts'][0]['respuesta'][:70]}\"")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark LLM en RPi4: Qwen2.5-0.5B vs TinyLlama vs Phi-2"
    )
    parser.add_argument("--quick", action="store_true",
                        help="Modo rápido (3 prompts en vez de 10)")
    parser.add_argument("--models-dir",
                        default=os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "models"),
                        help="Directorio de modelos GGUF")
    parser.add_argument("--output",
                        default=os.path.join(os.path.dirname(__file__), "resultados", "bench_llm.json"),
                        help="Archivo de salida JSON")
    args = parser.parse_args()

    models_dir = os.path.abspath(args.models_dir)
    prompts = PROMPTS[:3] if args.quick else PROMPTS

    print("=" * 60)
    print("BENCHMARK LLM — RPi4")
    print("=" * 60)
    print(f"Modelos en: {models_dir}")
    print(f"Prompts: {len(prompts)} | Modo: {'rápido' if args.quick else 'completo'}")
    print(f"Params: n_ctx={N_CTX}, n_threads={N_THREADS}, max_tokens={MAX_TOKENS}")

    hw = info_hardware()
    print(f"Hardware: {hw['plataforma']} | {hw['cpu_cores']} cores | "
          f"RAM: {hw['ram_total_mb']} MB total, {hw['ram_disponible_mb']} MB libre")
    print()

    resultados = []
    for modelo in MODELOS:
        print(f"\n--- {modelo['nombre']} ---")
        r = benchmark_modelo(modelo, models_dir, prompts)
        resultados.append(r)

    imprimir_tabla(resultados)

    # Guardar JSON
    salida = {
        "timestamp": datetime.datetime.now().isoformat(),
        "hardware": hw,
        "parametros": {
            "n_ctx": N_CTX,
            "n_threads": N_THREADS,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "top_k": TOP_K,
            "repeat_penalty": REPEAT_PENALTY,
        },
        "modo": "quick" if args.quick else "completo",
        "resultados": [r for r in resultados if r is not None],
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)

    print(f"Resultados guardados en: {args.output}")


if __name__ == "__main__":
    main()
