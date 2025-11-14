"""
LLM Chapterer App

This app uses a sliding window approach to analyze video content and identify
chapter boundaries. For each window, it collects overlapping annotations (SWT
TimeFrames and Whisper transcripts) and uses Qwen to detect
if a chapter boundary exists in that window. Chapter boundaries are marked as
TimePoint annotations with label "chapter boundary".
"""

import argparse
import logging
import json
import re
from typing import List, Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datetime import datetime

from clams import ClamsApp, Restifier
from clams.appmetadata import AppMetadata
from mmif import Mmif, View, AnnotationTypes, DocumentTypes


class LlmChapterer(ClamsApp):

    def __init__(self, model_name: str = "Qwen/Qwen2.5-32B-Instruct"):
        super().__init__()
        self.model_name = model_name
        self.model = None
        self.processor = None
        # Don't load model in __init__ - load lazily when needed
        self._model_loaded = False

    def _load_model(self):
        """Load the Qwen3-VL model and processor."""
        if self._model_loaded:
            return
        
        self.logger.info(f"Loading model: {self.model_name}")
        try:
            # Load tokenizer for text-only models
            self.processor = AutoTokenizer.from_pretrained(self.model_name)
            
            # Try loading with 8-bit quantization to reduce memory usage
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0
            )
            
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    quantization_config=quantization_config,
                    device_map="auto"
                )
            except Exception as quant_error:
                # Fallback to regular loading if quantization fails
                self.logger.warning(f"Quantization failed, trying regular load: {quant_error}")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    low_cpu_mem_usage=True
                )
            
            self._model_loaded = True
            self.logger.info("Model loaded successfully")
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise

    def _appmetadata(self):
        # see https://sdk.clams.ai/autodoc/clams.app.html#clams.app.ClamsApp._load_appmetadata
        # Also check out ``metadata.py`` in this directory.
        # When using the ``metadata.py`` leave this do-nothing "pass" method here.
        pass

    def _get_overlapping_timeframes(self, mmif: Mmif, window_start_ms: int, window_end_ms: int) -> List[Dict]:
        """Get TimeFrame annotations that overlap with the given time window."""
        overlapping = []
        
        # Find SWT detection views (scenes with text)
        for view in mmif.views:
            # Check if this is an SWT view
            app_uri = str(view.metadata.app) if hasattr(view.metadata, 'app') else ''
            if 'swt-detection' in app_uri.lower():
                timeframes = view.get_annotations(AnnotationTypes.TimeFrame)
                for tf in timeframes:
                    tf_start = tf.get_property('start', 0)
                    tf_end = tf.get_property('end', 0)
                    time_unit = tf.get_property('timeUnit', 'milliseconds')
                    
                    # Convert to milliseconds if needed
                    if time_unit == 'frame':
                        # Would need fps to convert, skip for now
                        continue
                    
                    # Check overlap
                    if tf_start < window_end_ms and tf_end > window_start_ms:
                        overlapping.append({
                            'start': tf_start,
                            'end': tf_end,
                            'label': tf.get_property('label', ''),
                            'type': 'swt_timeframe'
                        })
        
        return overlapping
    
    def _get_overlapping_transcript(self, mmif: Mmif, window_start_ms: int, window_end_ms: int) -> List[Dict]:
        """Get Whisper transcript sentences that overlap with the given time window."""
        sentences = []
        
        # Find Whisper views
        for view in mmif.views:
            app_uri = str(view.metadata.app) if hasattr(view.metadata, 'app') else ''
            if 'whisper' in app_uri.lower():
                # Get sentences, tokens, and alignments
                sentence_anns = view.get_annotations(AnnotationTypes.Sentence)
                alignments = view.get_annotations(AnnotationTypes.Alignment)
                
                # Build mapping from token ID to timeframe
                token_to_tf = {}
                for align in alignments:
                    target_id = align.get_property('target')
                    source_id = align.get_property('source')
                    try:
                        source_obj = mmif[source_id]
                        target_obj = mmif[target_id]
                        
                        # Check if source is TimeFrame and target is Token
                        if source_obj.at_type == AnnotationTypes.TimeFrame and target_obj.at_type == AnnotationTypes.Token:
                            token_to_tf[target_id] = source_obj
                    except:
                        pass
                
                # Process sentences
                for sent in sentence_anns:
                    # Get sentence tokens from targets property
                    token_ids = sent.get_property('targets', [])
                    if not token_ids:
                        continue
                    
                    # Find timeframes for all tokens in this sentence
                    token_timeframes = []
                    for token_id in token_ids:
                        if token_id in token_to_tf:
                            tf = token_to_tf[token_id]
                            time_unit = tf.get_property('timeUnit', 'milliseconds')
                            if time_unit == 'milliseconds':
                                token_timeframes.append(tf)
                    
                    if not token_timeframes:
                        continue
                    
                    # Get sentence timeframe from first and last token timeframes
                    tf_starts = [tf.get_property('start', 0) for tf in token_timeframes]
                    tf_ends = [tf.get_property('end', 0) for tf in token_timeframes]
                    sent_start = min(tf_starts)
                    sent_end = max(tf_ends)
                    
                    # Check overlap with window
                    if sent_start < window_end_ms and sent_end > window_start_ms:
                        text = sent.get_property('text', '')
                        if isinstance(text, str) and text.strip():
                            sentences.append({
                                'text': text,
                                'start': sent_start,
                                'end': sent_end,
                                'type': 'whisper_sentence'
                            })
        
        # Sort by start time
        sentences.sort(key=lambda x: x['start'])
        return sentences
    
    def _detect_chapter_boundary(self, window_start_ms: int, window_end_ms: int, 
                                  timeframes: List[Dict], transcript: List[Dict]) -> Optional[int]:
        """
        Use LLM to analyze text flow and return a boundary based on semantic content.
        Uses quote-based detection: LLM returns the text quote, then we find its timestamp.
        """
        # 1. Construct a unified narrative flow with visual markers
        # We create a list of events: (time, type, content)
        events = []
        
        # Add transcript sentences
        for sent in transcript:
            events.append({
                'time': sent['start'],
                'type': 'text',
                'content': sent['text'].strip()
            })
            
        # Add visual context changes
        # We only care about the START of a new visual scene for the marker
        for tf in timeframes:
            # Only add if it starts within this window (mostly)
            if tf['start'] >= window_start_ms:
                events.append({
                    'time': tf['start'],
                    'type': 'visual',
                    'content': f"[VISUAL SCENE CHANGE: {tf['label']}]"
                })

        # Sort by time to interleave them
        events.sort(key=lambda x: x['time'])
        
        # Build the text block
        narrative_text = ""
        for event in events:
            if event['type'] == 'visual':
                narrative_text += f"\n\n{event['content']}\n"
            else:
                narrative_text += f"{event['content']} "
        
        # Cleanup double spaces
        narrative_text = re.sub(r'\s+', ' ', narrative_text).strip()

        if not narrative_text:
            return None

        prompt = f"""You are an expert video editor analyzing a segment of a video for chapter boundaries.

Analyze the following narrative flow. It includes spoken transcript and [VISUAL SCENE CHANGE] markers.
Look for a "Chapter Boundary." This occurs when:
1. The topic of conversation changes significantly.
2. A new speaker starts a distinct new segment.
3. The visual scene changes in a way that aligns with a topic shift.

NARRATIVE CONTENT:

------------------

{narrative_text}

------------------

INSTRUCTIONS:

If a natural chapter boundary exists, identify the EXACT phrase (the first 5-10 words) where the new chapter starts. 
The phrase might be spoken text OR it might be a visual marker tag.

If no clear boundary exists, set has_boundary to false.

Required JSON format:
{{
  "has_boundary": true,
  "boundary_quote": "string containing the first few words of the new section" 
}}
OR
{{
  "has_boundary": false,
  "boundary_quote": null
}}
"""

        try:
            # Log input for debugging
            input_timestamp = datetime.now().isoformat()
            print(f"\n[{input_timestamp}] NARRATIVE INPUT (Window: {window_start_ms}ms - {window_end_ms}ms):")
            print("=" * 80)
            print(narrative_text[:500] + ("..." if len(narrative_text) > 500 else ""))
            print("=" * 80)

            messages = [{"role": "user", "content": prompt}]
            
            # Apply chat template
            input_text = self.processor.apply_chat_template(messages, tokenize=False)
            inputs = self.processor.encode(input_text, return_tensors="pt")
            
            # Move to device
            device = next(self.model.parameters()).device
            inputs = inputs.to(device)
            
            generated_ids = self.model.generate(
                inputs,
                max_new_tokens=128,
                temperature=0.1,  # Lower temp for more precision on quotes
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.processor.eos_token_id
            )
            
            # Decode only the newly generated tokens
            input_length = inputs.shape[1]
            generated_ids_new = generated_ids[0][input_length:]
            output_text = self.processor.decode(generated_ids_new, skip_special_tokens=True).strip()

            output_timestamp = datetime.now().isoformat()
            print(f"\n[{output_timestamp}] RAW OUTPUT FROM MODEL:")
            print("=" * 80)
            print(output_text)
            print("=" * 80)

            # Parse JSON
            result = self._extract_json(output_text)
            
            if result and result.get('has_boundary'):
                quote = result.get('boundary_quote')
                if quote:
                    # Find the timestamp of this quote
                    timestamp = self._find_timestamp_from_quote(quote, transcript, timeframes, window_start_ms, window_end_ms)
                    if timestamp:
                        print(f"[{output_timestamp}] Detected chapter boundary at {timestamp}ms (quote: '{quote}')")
                        return timestamp
            
            print(f"[{output_timestamp}] No chapter boundary detected in this window")
            return None

        except Exception as e:
            output_timestamp = datetime.now().isoformat()
            self.logger.error(f"[{output_timestamp}] Error detecting chapter boundary: {e}")
            print(f"[{output_timestamp}] ERROR: {e}")
            return None

    def _extract_json(self, text: str) -> Optional[Dict]:
        """Helper to reliably pull JSON out of LLM response."""
        try:
            # Try finding markdown json
            match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
            if match:
                return json.loads(match.group(1))
            
            # Try finding just braces
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                json_str = match.group(0)
                # Fix common issues
                json_str = re.sub(r',\s*}', '}', json_str)
                json_str = re.sub(r',\s*]', ']', json_str)
                return json.loads(json_str)
        except Exception as e:
            self.logger.debug(f"JSON extraction error: {e}")
        return None

    def _find_timestamp_from_quote(self, quote: str, transcript: List[Dict], timeframes: List[Dict], 
                                     window_start_ms: int, window_end_ms: int) -> Optional[int]:
        """
        Maps the returned quote back to a timestamp using fuzzy matching.
        """
        from difflib import SequenceMatcher
        
        clean_quote = quote.lower().strip().replace('"', '').replace("'", "").strip()
        
        # 1. Check if the quote is a Visual Marker
        if "visual scene change" in clean_quote.lower():
            # Extract the label
            for tf in timeframes:
                marker_str = f"visual scene change: {tf['label']}".lower()
                if marker_str in clean_quote.lower():
                    if window_start_ms <= tf['start'] <= window_end_ms:
                        return tf['start']
        
        # 2. Check if the quote is in the transcript
        # We iterate through sentences to find the best match
        best_score = 0
        best_timestamp = None
        
        for sent in transcript:
            # Compare the start of the sentence with the quote
            sent_text = sent['text'].lower().strip()
            
            # Try matching at the start of the sentence
            sent_start = sent_text[:len(clean_quote) + 20]  # Give some buffer
            
            ratio = SequenceMatcher(None, clean_quote, sent_start).ratio()
            
            # Also try matching anywhere in the sentence (in case quote is mid-sentence)
            if len(sent_text) > len(clean_quote):
                for i in range(len(sent_text) - len(clean_quote) + 1):
                    substring = sent_text[i:i + len(clean_quote) + 10]
                    sub_ratio = SequenceMatcher(None, clean_quote, substring).ratio()
                    if sub_ratio > ratio:
                        ratio = sub_ratio
            
            # Threshold for a match (0.7 is usually good for "first 5-10 words")
            if ratio > 0.7 and ratio > best_score:
                best_score = ratio
                best_timestamp = sent['start']
        
        if best_score > 0.7 and best_timestamp:
            if window_start_ms <= best_timestamp <= window_end_ms:
                self.logger.info(f"Mapped quote '{quote}' to timestamp {best_timestamp}ms (confidence: {best_score:.2f})")
                return best_timestamp
            
        self.logger.warning(f"Could not map quote '{quote}' to a timestamp (best score: {best_score:.2f})")
        return None

    def _annotate(self, mmif: Mmif, **parameters) -> Mmif:
        """Main annotation method using sliding window approach."""
        self.logger.debug(f"Annotating with parameters: {parameters}")
        
        # Get parameters
        model_name = parameters.get('modelName', self.model_name)
        if model_name != self.model_name:
            self.model_name = model_name
            self._model_loaded = False
        
        window_size_ms = int(parameters.get('windowSize', 120000))  # Default 120 seconds
        step_size_ms = int(parameters.get('stepSize', 60000))  # Default 60 seconds
        
        # Load model if not already loaded
        self._load_model()
        
        # Get video document
        video_docs = mmif.get_documents_by_type(DocumentTypes.VideoDocument)
        if not video_docs:
            self.logger.error("No video document found in MMIF")
            return mmif
        
        video_doc = video_docs[0]
        
        # Get video duration
        duration_ms = video_doc.get_property('duration', 0)
        if not duration_ms:
            # Try to calculate from frameCount and fps
            frame_count = video_doc.get_property('frameCount', 0)
            fps = video_doc.get_property('fps', 30)
            if frame_count and fps:
                duration_ms = int((frame_count / fps) * 1000)
        
        if duration_ms == 0:
            self.logger.error("Could not determine video duration")
            return mmif
        
        # Create new view for chapter boundary annotations
        new_view = mmif.new_view()
        self.sign_view(new_view, parameters)
        new_view.new_contain(AnnotationTypes.TimePoint)
        
        # Slide window across video
        chapter_boundaries = []
        window_start = 0
        
        self.logger.info(f"Analyzing video with {window_size_ms}ms windows, {step_size_ms}ms step")
        
        while window_start < duration_ms:
            window_end = min(window_start + window_size_ms, duration_ms)
            
            self.logger.debug(f"Processing window: {window_start}ms - {window_end}ms")
            
            # Get overlapping annotations
            timeframes = self._get_overlapping_timeframes(mmif, window_start, window_end)
            transcript = self._get_overlapping_transcript(mmif, window_start, window_end)
            
            # Log what we found
            self.logger.debug(f"Window {window_start}ms-{window_end}ms: Found {len(timeframes)} timeframes, {len(transcript)} transcript sentences")
            if transcript:
                self.logger.debug(f"  Transcript preview: {transcript[0]['text'][:50]}... ({len(transcript)} sentences)")
            
            # Detect chapter boundary
            boundary_timestamp = self._detect_chapter_boundary(
                window_start, window_end, timeframes, transcript
            )
            
            if boundary_timestamp:
                # Avoid duplicates (if boundary is near previous one, skip)
                if not chapter_boundaries or abs(boundary_timestamp - chapter_boundaries[-1]) > 10000:
                    chapter_boundaries.append(boundary_timestamp)
                    self.logger.info(f"Found chapter boundary at {boundary_timestamp}ms")
            
            # Move window
            window_start += step_size_ms
        
        # Create TimePoint annotations for chapter boundaries
        for timestamp_ms in chapter_boundaries:
            timepoint = new_view.new_annotation(AnnotationTypes.TimePoint)
            timepoint.add_property('timePoint', timestamp_ms)
            timepoint.add_property('timeUnit', 'milliseconds')
            timepoint.add_property('label', 'chapter boundary')
            timepoint.add_property('document', video_doc.id)
        
        self.logger.info(f"Created {len(chapter_boundaries)} chapter boundary annotations")
        
        return mmif


def get_app():
    """
    This function effectively creates an instance of the app class, without any arguments passed in, meaning, any
    external information such as initial app configuration should be set without using function arguments. The easiest
    way to do this is to set global variables before calling this.
    """
    return LlmChapterer()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", action="store", default="5000", help="set port to listen")
    parser.add_argument("--production", action="store_true", help="run gunicorn server")
    # add more arguments as needed
    # parser.add_argument(more_arg...)

    parsed_args = parser.parse_args()

    # create the app instance
    # if get_app() call requires any "configurations", they should be set now as global variables
    # and referenced in the get_app() function. NOTE THAT you should not change the signature of get_app()
    app = get_app()

    http_app = Restifier(app, port=int(parsed_args.port))
    # for running the application in production mode
    if parsed_args.production:
        http_app.serve_production()
    # development mode
    else:
        app.logger.setLevel(logging.DEBUG)
        http_app.run()
