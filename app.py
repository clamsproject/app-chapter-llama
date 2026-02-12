import argparse
import gc
import logging
import os
from pathlib import Path
from typing import Union

# Restrict to single GPU by default (set CUDA_VISIBLE_DEVICES before any CUDA operations)
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
from clams import ClamsApp, Restifier
from lightning_utilities.core.rank_zero import rank_zero_only
from mmif import Mmif, View, AnnotationTypes, DocumentTypes

from src.data.chapters import hms_to_sec
from src.data.single_video import SingleVideo
from src.data.utils_asr import PromptASR
from src.models.llama_inference import LlamaInference
from src.test.vidchapters_window import get_chapters
from tools.download.models import download_model

# Initialize rank for distributed logging (single GPU inference, so rank=0)
rank_zero_only.rank = 0


class ChapterLlamaApp(ClamsApp):

    def __init__(self):
        super().__init__()
        self._llm = None
        self._llm_model = None
        self._llm_quantization = None

    def _appmetadata(self):
        pass

    def _load_llm(self, model, quantization):
        """Load LLM with LoRA weights, reusing cached model if same config."""
        if quantization == "none":
            quantization = None

        if (
            self._llm is not None
            and self._llm_model == model
            and self._llm_quantization == quantization
        ):
            self.logger.info(f"Reusing cached LLM: model={model}, quantization={quantization}")
            return self._llm

        # Free old model if different config
        if self._llm is not None:
            self.logger.info("Freeing old LLM before loading new config")
            del self._llm
            self._llm = None
            gc.collect()
            torch.cuda.empty_cache()

        self.logger.info(f"Downloading LoRA model: {model}")
        model_path = download_model(model)

        self.logger.info(f"Loading LlamaInference: quantization={quantization}")
        self._llm = LlamaInference(
            ckpt_path="meta-llama/Llama-3.1-8B-Instruct",
            peft_model=model_path,
            quantization=quantization,
        )
        self._llm_model = model
        self._llm_quantization = quantization
        return self._llm

    def _annotate(self, mmif: Union[str, dict, Mmif], **parameters) -> Mmif:
        if not isinstance(mmif, Mmif):
            mmif = Mmif(mmif)

        # Get video or audio document
        docs = mmif.get_documents_by_type(DocumentTypes.VideoDocument)
        if not docs:
            docs = mmif.get_documents_by_type(DocumentTypes.AudioDocument)
        if not docs:
            self.logger.error("No VideoDocument or AudioDocument found in MMIF")
            return mmif

        for doc in docs:
            doc_path = Path(doc.location_path(nonexist_ok=False))
            self.logger.info(f"Processing: {doc_path}")

            # Step 1: ASR extraction
            self.logger.info("Extracting ASR...")
            single_video = SingleVideo(doc_path)
            prompt_generator = PromptASR(chapters=single_video)

            vid_id = single_video.video_ids[0]
            base_prompt = prompt_generator.get_prompt_test(vid_id)
            transcript = single_video.get_asr(vid_id)
            video_duration = single_video.get_duration(vid_id)

            # Free ASR model GPU memory
            del single_video
            gc.collect()
            torch.cuda.empty_cache()

            # Step 2: Load/reuse LLM
            model = parameters.get("model", "asr-10k")
            quantization = parameters.get("quantization", "4bit")
            window_token_size = parameters.get("windowTokenSize", 15000)
            first_window_only = parameters.get("firstWindowOnly", False)

            inference = self._load_llm(model, quantization)

            # Step 3: Generate chapters
            self.logger.info(f"Generating chapters (window_token_size={window_token_size})...")
            output_texts, chapters = get_chapters(
                inference,
                base_prompt,
                transcript,
                max_new_tokens=1024,
                do_sample=False,
                vid_duration=None,
                window_token_size=window_token_size,
                first_window_only=first_window_only,
            )

            if chapters is None:
                self.logger.error("Chapter generation failed")
                continue

            # Step 4: Create MMIF view with Chapter annotations
            view: View = mmif.new_view()
            self.sign_view(view, parameters)
            view.new_contain(
                AnnotationTypes.Chapter,
                timeUnit="milliseconds",
                document=doc.id,
            )

            timestamps = list(chapters.keys())
            titles = list(chapters.values())
            video_duration_ms = int(video_duration * 1000)

            for i, (timestamp, title) in enumerate(zip(timestamps, titles)):
                start_sec = hms_to_sec(timestamp)
                start_ms = int(start_sec * 1000)

                if i + 1 < len(timestamps):
                    end_sec = hms_to_sec(timestamps[i + 1])
                    end_ms = int(end_sec * 1000)
                else:
                    end_ms = video_duration_ms

                view.new_annotation(
                    AnnotationTypes.Chapter,
                    start=start_ms,
                    end=end_ms,
                    title=title,
                )

            self.logger.info(f"Generated {len(chapters)} chapters for {doc.id}")

        return mmif


def get_app():
    return ChapterLlamaApp()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--port", action="store", default="5000", help="set port to listen"
    )
    parser.add_argument(
        "--production", action="store_true", help="run gunicorn server"
    )
    parsed_args = parser.parse_args()

    app = get_app()

    http_app = Restifier(app, port=int(parsed_args.port))
    if parsed_args.production:
        http_app.serve_production()
    else:
        app.logger.setLevel(logging.DEBUG)
        http_app.run()
