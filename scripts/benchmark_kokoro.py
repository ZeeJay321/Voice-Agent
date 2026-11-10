"""Measure Kokoro TTS speed on this machine. Needs no API keys.

Uses the same model files, voice, language mapping and streaming call as the app's
KokoroTTSService, without a pipeline. Run inside the app image:

    docker run --rm -v "$PWD/scripts:/srv/scripts:ro" --entrypoint python voice-agent \
        -m scripts.benchmark_kokoro [--model-path PATH]
"""

import argparse
import asyncio
import importlib.metadata
import os
import statistics
import time
from pathlib import Path

from kokoro_onnx import Kokoro
from pipecat.services.kokoro.tts import KOKORO_CACHE_DIR, language_to_kokoro_language
from pipecat.transcriptions.language import Language

from app.tts import KOKORO_VOICE

SENTENCES = {
    "short": "Hi, how can I help you today?",
    "medium": (
        "I can book you in with Dr. Rivera next week, "
        "and I will send a reminder the day before your visit."
    ),
    "name+date": "I have Jane Testpatient down for Tuesday, March 14th at 2:30 PM.",
}
RUNS = 3  # run 1 is warm-up and discarded


def read_first_line(path: str) -> str | None:
    try:
        return Path(path).read_text().split("\n", 1)[0].strip()
    except OSError:
        return None


def cpu_info() -> str:
    quota = read_first_line("/sys/fs/cgroup/cpu.max")  # "max 100000" or "<quota> <period>"
    if quota and not quota.startswith("max"):
        q, period = quota.split()
        limit = f"{int(q) / int(period):.2f} CPUs (cgroup quota)"
    else:
        limit = "no cgroup quota"
    return f"os.cpu_count()={os.cpu_count()}, usable={len(os.sched_getaffinity(0))}, {limit}"


def memory_info() -> str:
    limit = read_first_line("/sys/fs/cgroup/memory.max")
    total_kb = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            total_kb = int(line.split()[1])
    total = f"MemTotal={total_kb / 1024 / 1024:.2f} GiB" if total_kb else "MemTotal=unknown"
    if limit and limit != "max":
        return f"cgroup limit={int(limit) / 1024**3:.2f} GiB, {total}"
    return f"no cgroup limit, {total}"


async def max_loop_stall(stop: asyncio.Event, out: list[float]):
    """Record the largest delay of a 10 ms sleep, to show whether synthesis blocks the loop."""
    worst = 0.0
    while not stop.is_set():
        t = time.perf_counter()
        await asyncio.sleep(0.01)
        worst = max(worst, time.perf_counter() - t - 0.01)
    out.append(worst)


async def synthesize(kokoro: Kokoro, text: str, lang: str) -> dict:
    stop, stall = asyncio.Event(), []
    watcher = asyncio.create_task(max_loop_stall(stop, stall))
    start = time.perf_counter()
    first = None
    samples = 0
    chunks = 0
    sample_rate = None
    async for audio, sr in kokoro.create_stream(text, voice=KOKORO_VOICE, lang=lang, speed=1.0):
        if first is None:
            first = time.perf_counter() - start
        samples += len(audio)
        chunks += 1
        sample_rate = sr
    total = time.perf_counter() - start
    stop.set()
    await watcher
    duration = samples / sample_rate
    return {
        "ttfa": first,
        "total": total,
        "audio": duration,
        "rtf": total / duration,
        "chunks": chunks,
        "sample_rate": sample_rate,
        "stall": stall[0],
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model-path", default=str(KOKORO_CACHE_DIR / "kokoro-v1.0.onnx"))
    parser.add_argument("--voices-path", default=str(KOKORO_CACHE_DIR / "voices-v1.0.bin"))
    args = parser.parse_args()

    print("== Environment")
    print(f"CPU:          {cpu_info()}")
    print(f"Memory:       {memory_info()}")
    for pkg in ("pipecat-ai", "kokoro-onnx", "onnxruntime"):
        print(f"{pkg + ':':<14}{importlib.metadata.version(pkg)}")
    print(f"Model:        {args.model_path} ({Path(args.model_path).stat().st_size / 1e6:.0f} MB)")
    lang = language_to_kokoro_language(Language.EN)
    print(f"Voice/lang:   {KOKORO_VOICE} / {lang}")

    t = time.perf_counter()
    kokoro = Kokoro(args.model_path, args.voices_path)
    load = time.perf_counter() - t
    print(f"Model load:   {load:.2f} s  (extra: paid per call, the app builds the service per call)")

    print(f"\n== Synthesis ({RUNS} runs each, run 1 discarded as warm-up, "
          f"median of the remaining {RUNS - 1} = their mean)")
    header = (f"{'sentence':<10} {'chars':>5} {'1st audio':>10} {'total':>8} {'audio':>7} "
              f"{'RTF':>6} {'chunks':>6} {'loop stall*':>11}")
    print(header)
    print("-" * len(header))
    sample_rate = None
    for name, text in SENTENCES.items():
        runs = [await synthesize(kokoro, text, lang) for _ in range(RUNS)][1:]
        med = {k: statistics.median(r[k] for r in runs) for k in ("ttfa", "total", "audio", "rtf")}
        sample_rate = runs[0]["sample_rate"]
        print(f"{name:<10} {len(text):>5} {med['ttfa'] * 1000:>8.0f}ms {med['total']:>7.2f}s "
              f"{med['audio']:>6.2f}s {med['rtf']:>6.2f} {runs[0]['chunks']:>6} "
              f"{max(r['stall'] for r in runs) * 1000:>9.0f}ms")
    print(f"\nKokoro output sample rate: {sample_rate} Hz")
    print("RTF = total synthesis time / audio duration (< 1 keeps up with real time).")
    print("* extra: worst event-loop delay during synthesis (high = blocks other audio).")


if __name__ == "__main__":
    asyncio.run(main())
