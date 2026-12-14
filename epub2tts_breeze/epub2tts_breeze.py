import argparse
import gc
import hashlib
import os
import re
import shutil
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import nltk
import numpy as np
import soundfile as sf
from ebooklib import epub
from mutagen import mp4
from nltk.tokenize import sent_tokenize
from tqdm import tqdm

from epub2tts_breeze.epub_export import export

warnings.filterwarnings("ignore")

MAX_CHUNK_CHARS = 250
MIN_CHUNK_CHARS = 40
MAX_ATTEMPTS = 3
WHISPER_MODEL = "medium.en"
# Holds this machine's --yield-to default
YIELD_FILE = Path(__file__).resolve().parent.parent / ".yield-to"
# Pauses in seconds
CHUNK_PAUSE = 0.25
PARAGRAPH_PAUSE = 0.6
CHAPTER_PAUSE = 2.0


def ensure_punkt():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        # NLTK rejects group-writable folders
        previous = os.umask(0o022)
        try:
            nltk.download("punkt_tab", download_dir=f"{sys.prefix}/nltk_data")
        finally:
            os.umask(previous)


def conditional_sentence_case(sent):
    words = sent.split()
    for i in range(len(words) - 2):
        if all(word.isupper() for word in words[i:i + 3]):
            return " ".join(words).lower().capitalize()
    return sent


def get_book(sourcefile):
    title = author = None
    chapters = []
    with open(sourcefile, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not chapters and title is None and line.startswith("Title:"):
                title = line.removeprefix("Title:").strip()
            elif not chapters and author is None and line.startswith("Author:"):
                author = line.removeprefix("Author:").strip()
            elif line.startswith("#"):
                chapters.append({"title": line.lstrip("#").strip(), "paragraphs": []})
            elif any(char.isalnum() for char in line):
                if not chapters:
                    chapters.append({"title": "", "paragraphs": []})
                chapters[-1]["paragraphs"].append(line)
    return [c for c in chapters if c["paragraphs"]], title, author


def validate_book(chapters, title, author):
    errors = []
    if not title:
        errors.append("Missing 'Title:' line at the top.")
    if not author:
        errors.append("Missing 'Author:' line at the top.")
    if not any(chapter["title"] for chapter in chapters):
        errors.append("Missing a chapter line starting with '#'.")
    if errors:
        sys.exit("\n".join(errors))


def split_long_sentence(sentence):
    if len(sentence) <= MAX_CHUNK_CHARS:
        return [sentence]
    pieces = []
    for clause in re.split(r"(?<=[,;:]) ", sentence):
        pieces += textwrap.wrap(clause, MAX_CHUNK_CHARS)
    return pieces


def split_paragraph(paragraph):
    """Pack sentences into chunks for speech."""
    chunks = []
    for sentence in sent_tokenize(paragraph):
        if not any(char.isalnum() for char in sentence):
            continue
        for piece in split_long_sentence(conditional_sentence_case(sentence)):
            if chunks and (
                len(chunks[-1]) + len(piece) < MAX_CHUNK_CHARS
                or len(chunks[-1]) < MAX_CHUNK_CHARS
                and len(piece) < MIN_CHUNK_CHARS
            ):
                chunks[-1] += " " + piece
            else:
                chunks.append(piece)
    return chunks


def merge_short_paragraphs(paragraphs):
    merged = []
    carry = ""
    for paragraph in paragraphs:
        carry = f"{carry} {paragraph}".strip()
        if len(carry) >= MIN_CHUNK_CHARS:
            merged.append(carry)
            carry = ""
    if carry:
        merged.append(carry)
    return merged


def chunk_chapters(chapters, notitles):
    """Return chapters as paragraphs of chunks."""
    result = []
    for chapter in chapters:
        paragraphs = list(chapter["paragraphs"])
        title = chapter["title"]
        if title and title != "Title" and not notitles:
            paragraphs[0] = f"{title}. {paragraphs[0]}"
        chunks = [split_paragraph(p) for p in merge_short_paragraphs(paragraphs)]
        result.append([c for c in chunks if c])
    return result


def chunk_path(workdir, voice_id, text):
    digest = hashlib.sha256(f"{voice_id}\n{text}".encode()).hexdigest()
    return workdir / f"{digest[:24]}.wav"


def save_audio(path, audio, sample_rate):
    # Never leave a partial file
    partial = path.with_name(f"partial-{path.name}")
    sf.write(partial, audio, sample_rate, subtype="PCM_16")
    os.replace(partial, path)


def max_seconds(text):
    return 5 + len(text) / 7


def is_plausible(text, seconds):
    return len(text) / 40 < seconds < max_seconds(text) - 0.1


def read_chunks(pending, sample, transcript, batch_size, yield_to):
    """Speak each pending text to its path."""
    import torch
    from epub2tts_breeze.breeze import SAMPLE_RATE, BreezeVoice, free_gpu

    if not torch.cuda.is_available():
        sys.exit("A CUDA GPU is required.")

    if yield_to:
        print(f"Yielding the GPU to {yield_to}.")
    voice = BreezeVoice(sample, transcript, yield_to)
    # Similar lengths batch best
    queue = sorted(pending.items(), key=lambda item: len(item[1]), reverse=True)
    attempts = {}
    seed = 42
    with tqdm(total=sum(len(text) for _, text in queue), unit="char") as bar:
        while queue:
            batch = queue[:batch_size]
            texts = [text for _, text in batch]
            try:
                audio = voice.speak(texts, seed, max_seconds(texts[0]))
            except torch.OutOfMemoryError:
                audio = None
            if audio is None:
                if batch_size == 1:
                    sys.exit("Not enough GPU memory for one passage.")
                batch_size = max(1, len(batch) // 2)
                tqdm.write(f"GPU memory full. Batch size is now {batch_size}.")
                free_gpu()
                continue
            seed += 1
            retry = []
            for (path, text), wave in zip(batch, audio, strict=True):
                if not is_plausible(text, len(wave) / SAMPLE_RATE):
                    attempts[path] = attempts.get(path, 0) + 1
                    if attempts[path] < MAX_ATTEMPTS:
                        retry.append((path, text))
                        continue
                    tqdm.write(f"Check this passage: {text}")
                save_audio(path, wave, SAMPLE_RATE)
                bar.update(len(text))
            queue = retry + queue[len(batch):]
    voice.unload()


def join_chapter(paragraphs, paths, partfile):
    pieces = []
    for chunks in paragraphs:
        for text in chunks:
            audio, rate = sf.read(paths[text], dtype="int16")
            pieces += [audio, np.zeros(int(CHUNK_PAUSE * rate), dtype="int16")]
        pieces[-1] = np.zeros(int(PARAGRAPH_PAUSE * rate), dtype="int16")
    pieces[-1] = np.zeros(int(CHAPTER_PAUSE * rate), dtype="int16")
    sf.write(partfile, np.concatenate(pieces), rate, subtype="PCM_16")


def escape_metadata(value):
    return re.sub(r"([=;#\\])", r"\\\1", value)


def write_metadata(path, parts, title, author, chapter_titles):
    start = 0
    with open(path, "w", encoding="utf-8") as file:
        file.write(";FFMETADATA1\n")
        file.write(f"ARTIST={escape_metadata(author)}\n")
        file.write(f"ALBUM={escape_metadata(title)}\n")
        file.write(f"TITLE={escape_metadata(title)}\n")
        file.write("DESCRIPTION=Made with https://github.com/aedocw/epub2tts-breeze\n")
        for part, chapter_title in zip(parts, chapter_titles, strict=True):
            end = start + round(sf.info(part).duration * 1000)
            file.write("[CHAPTER]\nTIMEBASE=1/1000\n")
            file.write(f"START={start}\nEND={end}\n")
            file.write(f"title={escape_metadata(chapter_title)}\n")
            start = end


def make_m4b(workdir, parts, outputfile):
    filelist = workdir / "filelist.txt"
    filelist.write_text("".join(f"file '{part.name}'\n" for part in parts))
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-stats",
            "-f", "concat", "-i", str(filelist),
            "-i", str(workdir / "metadata.txt"),
            "-map", "0:a", "-map_metadata", "1", "-map_chapters", "1",
            "-codec:a", "aac", str(outputfile),
        ],
        check=True,
    )


def add_cover(cover, outputfile):
    formats = {".png": mp4.MP4Cover.FORMAT_PNG}
    book = mp4.MP4(outputfile)
    imageformat = formats.get(cover.suffix.lower(), mp4.MP4Cover.FORMAT_JPEG)
    book["covr"] = [mp4.MP4Cover(cover.read_bytes(), imageformat=imageformat)]
    book.save()


def check_overwrite(outputfile):
    if outputfile.exists():
        answer = input(f"Overwrite '{outputfile}'? (y/n): ")
        if answer.lower() != "y":
            sys.exit("Stopped. Nothing was changed.")


def transcribe_sample(sample, path):
    import torch
    import whisper

    print("Transcribing the sample with Whisper.")
    result = whisper.load_model(WHISPER_MODEL).transcribe(
        str(sample), language="en", beam_size=5, fp16=torch.cuda.is_available()
    )
    text = result["text"].strip()
    if not text:
        sys.exit("Whisper found no speech in the sample.")
    path.write_text(f"{text}\n", encoding="utf-8")
    print(f"Saved transcript to {path}:\n{text}")
    gc.collect()
    torch.cuda.empty_cache()


def read_transcript(sample, transcript):
    path = transcript or sample.with_suffix(".txt")
    if not path.is_file():
        if transcript:
            sys.exit(f"Transcript not found: {path}")
        transcribe_sample(sample, path)
    return " ".join(path.read_text(encoding="utf-8").split())


def default_yield():
    return YIELD_FILE.read_text().strip() if YIELD_FILE.is_file() else ""


def parse_args():
    parser = argparse.ArgumentParser(
        prog="epub2tts-breeze",
        description="Read a text file to audiobook format",
    )
    parser.add_argument("sourcefile", type=Path, help="The epub or text file to process")
    parser.add_argument("--sample", type=Path, help="Voice sample to clone")
    parser.add_argument(
        "--transcript",
        type=Path,
        help="Exact words of the sample (default: sample name with .txt, or Whisper)",
    )
    parser.add_argument("--cover", type=Path, help="Image to use for cover")
    parser.add_argument(
        "--notitles", action="store_true", help="Do not read chapter titles"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Passages to read at once (default: %(default)s)",
    )
    parser.add_argument(
        "--yield-to",
        metavar="SCRIPT",
        default=default_yield(),
        help="Free the GPU while this Python script runs (default: off)",
    )
    parser.add_argument(
        "--naming",
        choices=["auto", "toc", "heading", "class", "fallback"],
        help="Chapter naming method (default: auto, with preview)",
    )
    args = parser.parse_args()
    args.yield_to = Path(args.yield_to).name
    if not args.sourcefile.is_file():
        parser.error(f"file not found: {args.sourcefile}")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.sourcefile.suffix.lower() != ".epub":
        if args.sample is None:
            parser.error("--sample is required to read a text file")
        for path in (args.sample, args.cover):
            if path and not path.is_file():
                parser.error(f"file not found: {path}")
    return args


def main():
    args = parse_args()
    ensure_punkt()

    if args.sourcefile.suffix.lower() == ".epub":
        source = str(args.sourcefile)
        export(epub.read_epub(source), source, naming_method=args.naming)
        return

    chapters, title, author = get_book(args.sourcefile)
    validate_book(chapters, title, author)
    outputfile = args.sourcefile.with_name(
        f"{args.sourcefile.stem} ({args.sample.stem}).m4b"
    )
    check_overwrite(outputfile)
    transcript = read_transcript(args.sample, args.transcript)

    workdir = args.sourcefile.with_name(f"{args.sourcefile.stem}-work")
    workdir.mkdir(exist_ok=True)
    sample_hash = hashlib.sha256(args.sample.read_bytes()).hexdigest()
    voice_id = f"{sample_hash}\n{transcript}"

    book = chunk_chapters(chapters, args.notitles)
    texts = [text for chapter in book for chunks in chapter for text in chunks]
    paths = {text: chunk_path(workdir, voice_id, text) for text in texts}
    pending = {path: text for text, path in paths.items() if not path.exists()}
    print(f"{len(paths)} passages, {len(pending)} left to read.")
    if pending:
        read_chunks(
            pending, str(args.sample), transcript, args.batch_size, args.yield_to
        )

    parts = [workdir / f"part{i}.flac" for i in range(1, len(book) + 1)]
    for paragraphs, part in zip(book, parts):
        join_chapter(paragraphs, paths, part)
    chapter_titles = [chapter["title"] or "Untitled" for chapter in chapters]
    write_metadata(workdir / "metadata.txt", parts, title, author, chapter_titles)
    make_m4b(workdir, parts, outputfile)
    if args.cover:
        add_cover(args.cover, outputfile)
    shutil.rmtree(workdir)
    print(f"Saved {outputfile}")


if __name__ == "__main__":
    main()
