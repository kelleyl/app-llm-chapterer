"""
The purpose of this file is to define the metadata of the app with minimal imports.

DO NOT CHANGE the name of the file
"""
import pathlib
import re

from mmif import DocumentTypes, AnnotationTypes

from clams.app import ClamsApp
from clams.appmetadata import AppMetadata


# DO NOT CHANGE the function name
def appmetadata() -> AppMetadata:
    """
    Function to set app-metadata values and return it as an ``AppMetadata`` obj.
    Read these documentations before changing the code below
    - https://sdk.clams.ai/appmetadata.html metadata specification.
    - https://sdk.clams.ai/autodoc/clams.appmetadata.html python API
    
    :return: AppMetadata object holding all necessary information.
    """
    
    # first set up some basic information
    metadata = AppMetadata(
        name="LLM Chapterer",
        description="Uses a sliding window approach to analyze video content and identify chapter boundaries. For each window, collects overlapping annotations (SWT TimeFrames and Whisper transcripts) and uses SmolLM2-135M-Instruct to detect chapter boundaries, marked as TimePoint annotations.",
        app_license="Apache2.0",
        identifier="llm-chapterer",
        url="https://github.com/clamsproject/app-llm-chapterer",
        analyzer_version="Qwen2.5-1.5B-Instruct",
        analyzer_license="Apache2.0",
    )
    
    # Input: VideoDocument and annotations from SWT and Whisper
    metadata.add_input(DocumentTypes.VideoDocument)
    metadata.add_input(AnnotationTypes.TimeFrame)  # From SWT detection
    metadata.add_input(AnnotationTypes.Sentence)  # From Whisper transcript
    
    # Output: TimePoint annotations for chapter boundaries
    metadata.add_output(AnnotationTypes.TimePoint)
    
    # Runtime parameters
    metadata.add_parameter(
        name='modelName',
        description='HuggingFace model identifier for the language model to use',
        type='string',
        default='Qwen/Qwen2.5-1.5B-Instruct'
    )
    
    metadata.add_parameter(
        name='windowSize',
        description='Size of the sliding window in milliseconds for analyzing video content',
        type='integer',
        default='120000'
    )
    
    metadata.add_parameter(
        name='stepSize',
        description='Step size in milliseconds for sliding the window across the video',
        type='integer',
        default='60000'
    )
    
    # Return the compiled metadata instance
    return metadata


# DO NOT CHANGE the main block
if __name__ == '__main__':
    import sys
    metadata = appmetadata()
    for param in ClamsApp.universal_parameters:
        metadata.add_parameter(**param)
    sys.stdout.write(metadata.jsonify(pretty=True))
