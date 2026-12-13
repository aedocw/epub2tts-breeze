import gc
import subprocess
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList

BREEZE_DIR = Path(__file__).resolve().parent.parent / "vendor" / "breeze-tts"
if not BREEZE_DIR.is_dir():
    sys.exit("Breeze TTS code missing. See README install steps.")
sys.path.insert(0, str(BREEZE_DIR))

from breeze_infer.runtime import (
    load_runtime,
    set_all_seeds,
    update_generation_config_for_breeze,
)
from breeze_infer.templates import get_template, prepare_inputs
from models.logits_process import GeneratedTokenRepetitionPenaltyLogitsProcessor

MODEL_ID = "BreezeBlue/Breeze-TTS-2"
MODEL_REVISION = "3e28c5151381a722f1d8661b4118c298caa77aa4"
SAMPLE_RATE = 24000
FRAMES_PER_SECOND = 12.5

# Match the Python process only
CALL_SCRIPT = r"^([^ ]*/)?python3? ([^ ]*/)?check_missing_calls\.py"
# Routine runs finish before this
CALL_GRACE_SECONDS = 10
CALL_POLL_SECONDS = 2

# Loading peaks near 6 GB
MIN_FREE_MEMORY_GB = 8
MEMORY_POLL_SECONDS = 30


class CallStarted(Exception):
    """Call processing needs the GPU."""


def calls_running(min_age=0):
    command = ["pgrep", "-f"]
    if min_age:
        command += ["--older", str(min_age)]
    result = subprocess.run(command + [CALL_SCRIPT], capture_output=True)
    if result.returncode > 1:
        raise RuntimeError(f"pgrep failed: {result.stderr.decode().strip()}")
    return result.returncode == 0


class CallGuard(LogitsProcessor):
    """Stop a batch when calls need processing."""

    def __init__(self):
        self.last_check = 0

    def __call__(self, input_ids, scores):
        now = time.monotonic()
        if now - self.last_check >= CALL_POLL_SECONDS:
            self.last_check = now
            if calls_running(CALL_GRACE_SECONDS):
                raise CallStarted
        return scores


class BreezeVoice:
    def __init__(self, sample, transcript):
        self.sample = sample
        self.transcript = transcript
        self.model = None

    def load(self):
        path = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION))
        wait_for_calls()
        wait_for_memory()
        tokenizer, model, codec = load_runtime(
            path, device="cpu", attn_implementation="eager"
        )
        update_generation_config_for_breeze(model)
        # Calls may have started during load
        wait_for_calls()
        model.to("cuda")
        codec.model.to("cuda")
        codec.device = codec.model.device
        self.tokenizer, self.model, self.codec = tokenizer, model, codec

    def unload(self):
        self.tokenizer = self.model = self.codec = None
        free_gpu()

    def speak(self, texts, seed, max_seconds):
        """Return one audio array per text."""
        while True:
            if self.model is None:
                self.load()
            try:
                return self.generate(texts, seed, max_seconds)
            except CallStarted:
                pass
            tqdm.write("Call processing started. Freeing the GPU.")
            self.unload()
            wait_for_calls()
            tqdm.write("Call processing finished. Resuming.")

    def generate(self, texts, seed, max_seconds):
        requests = [
            {
                "id": str(i),
                "text": text,
                "speaker": "S0",
                "ref_audio_path": self.sample,
                "ref_text": self.transcript,
            }
            for i, text in enumerate(texts)
        ]
        set_all_seeds(seed)
        inputs = prepare_inputs(
            self.tokenizer,
            self.codec,
            self.model,
            requests,
            get_template("ref_clone_tata"),
            guidance_scale=1.0,
            guidance_scale_ref=None,
            guidance_scale_ins=None,
        )
        with torch.inference_mode():
            audio = self.model.generate(
                **inputs,
                output_audio=True,
                audio_tokenizer=self.codec,
                logits_processor=LogitsProcessorList(
                    [CallGuard(), GeneratedTokenRepetitionPenaltyLogitsProcessor(1.1)]
                ),
                max_new_tokens=int(max_seconds * FRAMES_PER_SECOND),
            )
        return [a.detach().float().cpu().numpy().reshape(-1) for a in audio]


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def wait_for_calls():
    if calls_running():
        tqdm.write("Waiting for call processing to finish.")
    while calls_running():
        time.sleep(CALL_POLL_SECONDS)


def free_memory_gb():
    with open("/proc/meminfo") as file:
        for line in file:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def wait_for_memory():
    if free_memory_gb() < MIN_FREE_MEMORY_GB:
        tqdm.write(f"Waiting for {MIN_FREE_MEMORY_GB} GB of free system memory.")
    while free_memory_gb() < MIN_FREE_MEMORY_GB:
        time.sleep(MEMORY_POLL_SECONDS)
