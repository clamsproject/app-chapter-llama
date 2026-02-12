"""
The purpose of this file is to define the metadata of the app with minimal imports.
"""

from clams.app import ClamsApp
from clams.appmetadata import AppMetadata
from mmif import DocumentTypes, AnnotationTypes


APP_LICENSE = "Apache 2.0"


def appmetadata() -> AppMetadata:
    metadata = AppMetadata(
        name="Chapter-Llama",
        description="A CLAMS wrapper for Chapter-Llama, a video chaptering system that uses "
        "LLMs (Llama-3.1-8B-Instruct with LoRA adapters) to partition long videos "
        "into chapters with timestamps and titles. It processes speech transcripts "
        "(ASR) as text input to the LLM.",
        app_license=APP_LICENSE,
        identifier="app-chapter-llama",
        url="https://github.com/clamsproject/app-chapter-llama",
    )
    metadata.add_input_oneof(DocumentTypes.VideoDocument, DocumentTypes.AudioDocument)
    metadata.add_output(AnnotationTypes.Chapter, timeUnit="milliseconds")

    metadata.add_parameter(
        name="model",
        type="string",
        default="asr-10k",
        choices=["asr-10k", "asr-1k", "captions_asr-10k", "captions_asr-1k"],
        description="Chapter-Llama LoRA model variant to use.",
    )
    metadata.add_parameter(
        name="windowTokenSize",
        type="integer",
        default=15000,
        description="Token size for each processing window. Longer videos are split "
        "into windows of this size.",
    )
    metadata.add_parameter(
        name="firstWindowOnly",
        type="boolean",
        default=False,
        description="Process only the first window (for debugging).",
    )
    metadata.add_parameter(
        name="quantization",
        type="string",
        default="4bit",
        choices=["4bit", "8bit", "none"],
        description="Quantization method to reduce GPU memory usage. "
        "'4bit' reduces ~75%, '8bit' reduces ~50%, 'none' uses full precision.",
    )

    return metadata


if __name__ == "__main__":
    import sys

    metadata = appmetadata()
    for param in ClamsApp.universal_parameters:
        metadata.add_parameter(**param)
    sys.stdout.write(metadata.jsonify(pretty=True))
