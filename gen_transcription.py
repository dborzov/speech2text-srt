import sys
import os
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


def format_timestamp(seconds):
    """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def trim_repeated_chars(text, max_repetitions=10):
    """Trim excessively repeated characters in text"""
    import re

    # Replace sequences of the same character repeated more than max_repetitions times
    # This regex finds any character repeated consecutively
    def replace_repetition(match):
        char = match.group(1)
        count = len(match.group(0))
        if count > max_repetitions:
            # Keep only max_repetitions of the character plus "..."
            return char * max_repetitions + "..."
        return match.group(0)

    # Match any character repeated 2 or more times
    result = re.sub(r"(.)\1+", replace_repetition, text)
    return result


def wrap_subtitle_text(text, max_chars_per_line=100, max_lines=2):
    """Wrap subtitle text to fit within character limits"""
    words = text.split()
    lines = []
    current_line = []
    current_length = 0

    for word in words:
        word_length = len(word)
        # +1 for space before word (except first word)
        space_needed = word_length + (1 if current_line else 0)

        if current_length + space_needed <= max_chars_per_line:
            current_line.append(word)
            current_length += space_needed
        else:
            if current_line:
                lines.append(" ".join(current_line))
            current_line = [word]
            current_length = word_length

            # If we've reached max lines, truncate
            if len(lines) >= max_lines:
                break

    # Add remaining words to last line
    if current_line and len(lines) < max_lines:
        lines.append(" ".join(current_line))

    return "\n".join(lines[:max_lines])


def generate_srt(chunks, output_path):
    """Generate SRT subtitle file from transcription segments"""
    with open(output_path, "w", encoding="utf-8") as f:
        entry_num = 1

        for chunk in chunks:
            start_time = chunk["timestamp"][0]
            end_time = chunk["timestamp"][1]
            text = chunk["text"].strip()

            # Skip chunks with missing timestamps
            if start_time is None or end_time is None:
                continue

            # Skip chunks where end time is before or equal to start time
            if end_time <= start_time:
                print(
                    f"Warning: Skipping entry with invalid timestamps: {start_time} -> {end_time}"
                )
                continue

            # Trim excessive repeated characters
            text = trim_repeated_chars(text)

            # Wrap text to fit subtitle formatting requirements
            text = wrap_subtitle_text(text)

            # Skip empty text after processing
            if not text:
                continue

            # Write SRT entry for each segment
            f.write(f"{entry_num}\n")
            f.write(
                f"{format_timestamp(start_time)} --> {format_timestamp(end_time)}\n"
            )
            f.write(f"{text}\n\n")
            entry_num += 1


def generate_text(chunks, output_path):
    """Generate plain text transcription file from transcription segments"""
    with open(output_path, "w", encoding="utf-8") as f:
        # Write a header
        f.write("# Transcription\n\n")

        for chunk in chunks:
            text = chunk["text"].strip()

            # Skip empty text
            if not text:
                continue

            # Write each text segment as a paragraph
            f.write(f"{text}\n\n")


def main():
    # Check for command-line argument
    if len(sys.argv) != 2:
        print("Usage: python gen_transcription.py <path_to_mp3_file>")
        sys.exit(1)

    mp3_path = sys.argv[1]

    # Verify input file exists
    if not os.path.exists(mp3_path):
        print(f"Error: File '{mp3_path}' not found")
        sys.exit(1)

    # Generate output paths with .srt and .md extensions
    base_path = os.path.splitext(mp3_path)[0]
    srt_path = f"{base_path}.fr.srt"
    md_path = f"{base_path}.md"

    # Set device and model details
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model_id = "openai/whisper-large-v3-turbo"

    print("Loading model...")
    # Load model and processor
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)
    processor = AutoProcessor.from_pretrained(model_id)

    # Build the ASR pipeline, specifying French as the language
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        dtype=torch_dtype,
        device=device,
    )

    print(f"Transcribing '{mp3_path}'...")
    # Transcribe with French language set and segment-level timestamps
    result = pipe(mp3_path, language="french", return_timestamps=True)

    # Generate SRT and text files
    if "chunks" in result and len(result["chunks"]) > 0:
        generate_srt(result["chunks"], srt_path)
        print(f"Successfully generated subtitle file: {srt_path}")

        generate_text(result["chunks"], md_path)
        print(f"Successfully generated text transcription file: {md_path}")
    else:
        print("Error: No chunks found in transcription result")
        sys.exit(1)


if __name__ == "__main__":
    main()
