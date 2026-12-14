epub2tts-breeze is a free and open source python app to easily create a full-featured audiobook from an epub or text file using realistic voice-cloning text-to-speech by [Breeze TTS 2](https://github.com/breezeblue-ai/breeze-tts). It is based on [epub2tts-chatterbox](https://github.com/aedocw/epub2tts-chatterbox).

**License note:** Breeze TTS 2 model weights and the audio you make with them are for research and non-commercial use only.

## 🚀 Features

- [x] Creates standard format M4B audiobook file
- [x] Automatic chapter break detection
- [x] Embeds cover art if specified
- [x] Reads many passages at once for speed
- [x] Resumes where it left off if interrupted
- [x] Can free the GPU while another script runs
- [x] NOTE: epub file must be DRM-free

## 📦 Install

Requires Linux, Python 3.11, `ffmpeg`, and an NVIDIA GPU with 12 GB of memory. The first run downloads about 7 GB of model files, plus 1.5 GB for Whisper if it transcribes a sample.

```
sudo apt install ffmpeg
git clone https://github.com/aedocw/epub2tts-breeze.git
cd epub2tts-breeze
git clone https://github.com/breezeblue-ai/breeze-tts vendor/breeze-tts
git -C vendor/breeze-tts checkout a43d19e718b322e1cb3b2aa66f6d37d7945f4b21
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .
```

Use `pip install -e .`, not `pip install .`, so the app can find `vendor/breeze-tts`.

## 📖 Usage

1. Activate the virtual environment: `source .venv/bin/activate`
2. Extract the epub to text and cover image: `epub2tts-breeze mybook.epub`
3. **Edit mybook.txt**, replacing `# Part 1` etc with desired chapter names, and removing anything you do not want read. Keep the `Title:` and `Author:` lines at the top.
4. Make the audiobook: `epub2tts-breeze mybook.txt --cover mybook.png --sample voice.wav`

### Voice sample

Use 10 to 15 seconds of clean speech, with no music or background noise. The app also needs the exact words of the sample. It looks for a text file with the same name, such as `voice.txt` for `voice.wav`. If there isn't one, Whisper writes it for you. Check that file, since mistakes in it can hurt the voice. Use `--transcript` to choose a different file.

### All options

* `-h, --help` - show this help message and exit
* `--sample voice.wav` - Voice sample to clone
* `--transcript voice.txt` - Exact words of the sample (default: sample name with .txt, or Whisper)
* `--cover image.[jpg|png]` - Image to use for cover
* `--notitles` - Do not read chapter titles
* `--batch-size N` - Passages to read at once (default: 16). 32 is faster but nearly fills a 12 GB GPU
* `--yield-to SCRIPT` - Free the GPU while this Python script runs (default: off)
* `--naming METHOD` - Chapter naming method: auto, toc, heading, class, or fallback

### Resuming

Finished passages are saved in `mybook-work`. Run the same command again to resume. If you edit the text, only changed passages are read again. The folder is removed when the audiobook is done.

## 🤝 Sharing the GPU

If another Python script needs the same GPU, name it with `--yield-to other_script.py`. If that script runs for more than 10 seconds, the app drops its current batch, frees the GPU, waits for the script to finish, then reads the batch again.

To turn this on for every run, put the script name in a file called `.yield-to` in this folder. Use `--yield-to ""` to turn it off for one run.

## 🧠 System memory

The app waits for 8 GB of free system memory before it loads the model.
