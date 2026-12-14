from setuptools import setup

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="epub2tts-breeze",
    description="Tool to read an epub to audiobook using Breeze TTS",
    author="Christopher Aedo aedo.dev",
    author_email="c@aedo.dev",
    url="https://github.com/aedocw/epub2tts-breeze",
    license="GPL 3.0",
    version="0.1.0",
    packages=["epub2tts_breeze"],
    install_requires=requirements,
    entry_points={
        "console_scripts": ["epub2tts-breeze = epub2tts_breeze:main"]
    },
)
