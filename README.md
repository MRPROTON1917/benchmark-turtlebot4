# Comparativa de motores STT / LLM / TTS para RPi4

Benchmarks para evaluar alternativas en el contexto del TurtleBot4 (RPi4, 4GB RAM, ARM Cortex-A72).

## Benchmarks incluidos

| Script | Comparación | Baseline actual |
|---|---|---|
| `bench_llm.py` | Qwen2.5-0.5B vs TinyLlama-1.1B vs Phi-2 | Qwen2.5-0.5B Q5_K_M |
| `bench_stt.py` | faster-whisper vs Vosk | faster-whisper tiny int8 |
| `bench_tts.py` | pyttsx3 vs Piper vs Coqui | pyttsx3 (espeak) |

## Instalación

```bash
pip install psutil vosk piper-tts
# Opcional (pesado, ~800 MB): pip install TTS
```

## Descarga de modelos

### LLM (guardar en `../models/`)

```bash
cd ../models/

# TinyLlama 1.1B (~670 MB)
wget -O tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"

# Phi-2 2.7B (~1.6 GB) — CUIDADO: ajustado en RPi4 4GB
wget -O phi-2.Q4_K_M.gguf \
  "https://huggingface.co/TheBloke/phi-2-GGUF/resolve/main/phi-2.Q4_K_M.gguf"
```

### Vosk (modelo español)

```bash
cd ../models/
wget https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip
unzip vosk-model-small-es-0.42.zip
rm vosk-model-small-es-0.42.zip
```

### Piper (voz española)

```bash
mkdir -p ../models/piper
cd ../models/piper

wget -O es_ES-davefx-medium.onnx \
  "https://huggingface.co/rhasspy/piper-voices/resolve/main/es/es_ES/davefx/medium/es_ES-davefx-medium.onnx"

wget -O es_ES-davefx-medium.onnx.json \
  "https://huggingface.co/rhasspy/piper-voices/resolve/main/es/es_ES/davefx/medium/es_ES-davefx-medium.onnx.json"
```

## Uso

### 1. Benchmark LLM

```bash
python3 bench_llm.py           # completo (10 prompts × 3 modelos)
python3 bench_llm.py --quick   # rápido (3 prompts)
```

### 2. Benchmark STT

```bash
# Primero generar audio de prueba (una sola vez)
python3 bench_stt.py --generar-audio

# O grabar desde micrófono
python3 bench_stt.py --grabar

# Ejecutar benchmark
python3 bench_stt.py           # completo
python3 bench_stt.py --quick   # rápido
```

### 3. Benchmark TTS

```bash
python3 bench_tts.py           # completo (10 frases × 3 motores)
python3 bench_tts.py --quick   # rápido (3 frases)
```

Los WAVs generados se guardan en `resultados/` para comparar calidad auditiva.

## Resultados

Los resultados se guardan en JSON en `resultados/`:
- `bench_llm.json`
- `bench_stt.json`
- `bench_tts.json`

## Métricas medidas

| Métrica | Descripción |
|---|---|
| Tiempo de carga | Segundos para inicializar el motor/modelo |
| RAM pico | Memoria RSS máxima durante la operación |
| Tokens/s | (LLM) Velocidad de generación |
| 1er token | (LLM) Latencia hasta el primer token |
| WER | (STT) Word Error Rate vs texto original |
| RTF | (TTS) Real-Time Factor: síntesis/duración audio (< 1.0 = tiempo real) |
| CPU% | Uso de CPU durante la operación |

## Notas para RPi4

- **Phi-2 (2.7B)**: Con Q4_K_M ocupa ~1.75 GB en RAM. En una RPi4 de 4GB sin swap puede causar OOM. El script verifica RAM antes de cargar y lo salta si no hay suficiente.
- **Coqui TTS**: Requiere PyTorch (~800 MB en disco). Combinado con el modelo puede consumir >2 GB de RAM. Marcado como opcional.
- **Piper TTS**: Ligero, diseñado para dispositivos embebidos. Usa ONNX Runtime.
- **Vosk**: Muy ligero (~40 MB modelo). Diseñado para offline/embebido.
