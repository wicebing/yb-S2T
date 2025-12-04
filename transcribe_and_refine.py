"""
Transcribe long audio files (hours, ~100MB) into text and refine using Gemini (Google Generative AI).

Workflow:
- Split large audio into chunks with ffmpeg (default chunk 10 minutes).
- Transcribe chunks locally using available whisper implementation (faster-whisper preferred, fallback to openai/whisper).
- Concatenate chunk transcripts into one draft transcript.
- Optionally refine/punctuate/summarize using Gemini API (via google.generativeai lib if installed, or via REST fallback).

Reads Gemini API key from `gemini_config/gemini_key.txt` by default.

Notes:
- Install ffmpeg (system) or imageio-ffmpeg. ffmpeg must be accessible.
- Install at least one STT backend (faster-whisper recommended):
    pip install faster-whisper
  or for OpenAI whisper:
    pip install -U openai-whisper

Usage:
    python transcribe_and_refine.py "F:\\運動醫學課程影片\\my_long_file.mp3" -o propAudio --model text-bison-001

"""

import argparse
import os
import shutil
import subprocess
import tempfile
import traceback
from pathlib import Path
from typing import List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

# Detect torch / CUDA availability early so fallbacks can use GPU when present
TORCH_AVAILABLE = False
TORCH_CUDA = False
try:
    import torch as _torch
    TORCH_AVAILABLE = True
    try:
        TORCH_CUDA = _torch.cuda.is_available()
    except Exception:
        TORCH_CUDA = False
except Exception:
    TORCH_AVAILABLE = False
    TORCH_CUDA = False

# Diagnostic print to help users debug GPU/torch environment when script starts
try:
    if TORCH_AVAILABLE:
        print(f"torch available: version={_torch.__version__}")
        print(f"torch.cuda.is_available() -> {TORCH_CUDA}")
        if TORCH_CUDA:
            print("CUDA is available. GPU will be used for processing.")
        else:
            print("CUDA is not available. Falling back to CPU.")
        try:
            cuda_runtime = _torch.version.cuda if hasattr(_torch, 'version') else None
            print(f"torch.cuda runtime version: {cuda_runtime}")
        except Exception:
            print("Unable to determine CUDA runtime version.")
    else:
        print("torch not available in current Python environment.")
except Exception as e:
    print(f"Error during torch diagnostics: {e}")

# Ensure all dependencies are installed
REQUIRED_PACKAGES = ['torch', 'faster_whisper', 'onnxruntime-gpu', 'imageio-ffmpeg', 'requests', 'google-generativeai']
for pkg in REQUIRED_PACKAGES:
    try:
        __import__(pkg)
        print(f"{pkg} is installed.")
    except ImportError:
        print(f"{pkg} is not installed. Please install it using 'pip install {pkg}'.")

def print_backend_versions():
    """Print versions of key packages to help diagnose which backends are available."""
    try:
        print('Python version:', subprocess.run(['python','--version'], capture_output=True, text=True).stdout.strip())
    except Exception:
        pass
    try:
        import importlib
        for pkg in ('torch', 'faster_whisper', 'whisper', 'onnxruntime', 'ctranslate2'):
            try:
                m = importlib.import_module(pkg)
                ver = getattr(m, '__version__', None) or getattr(m, 'version', None)
                print(f'{pkg} version: {ver}')
            except Exception:
                print(f'{pkg} not installed')
    except Exception:
        pass


print_backend_versions()


def is_media_file(filename: str) -> bool:
    lower = filename.lower()
    exts = ('.mp3', '.wav', '.flac', '.m4a', '.mp4', '.mov', '.mkv')
    return lower.endswith(exts)


def read_gemini_key(path: str = 'gemini_config/gemini_key.txt') -> str:
    p = Path(path)
    if not p.exists():
        return ''
    return p.read_text(encoding='utf-8').strip()


def ensure_ffmpeg() -> str:
    # return ffmpeg executable name/path or raise
    from shutil import which
    ff = which('ffmpeg')
    if ff:
        return ff
    # try imageio-ffmpeg
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except Exception:
        raise FileNotFoundError('ffmpeg not found in PATH and imageio-ffmpeg not installed')


def compute_wav_stats(wav_path: str):
    """Return simple stats (duration, rms, max) for a WAV file. Uses wave + numpy.
    Non-fatal: returns None on error.
    """
    try:
        import wave
        import numpy as _np
        with wave.open(wav_path, 'rb') as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            fr = wf.getframerate()
            nframes = wf.getnframes()
            duration = nframes / float(fr) if fr else 0.0
            frames = wf.readframes(nframes)
            if sampwidth == 2:
                dtype = _np.int16
            elif sampwidth == 4:
                dtype = _np.int32
            else:
                dtype = _np.int16
            arr = _np.frombuffer(frames, dtype=dtype)
            if n_channels > 1:
                arr = arr.reshape(-1, n_channels)
                arr = arr.mean(axis=1)
            # normalize to -1..1
            max_val = float(_np.iinfo(dtype).max)
            arrf = arr.astype('float32') / max_val
            rms = float(_np.sqrt((arrf ** 2).mean())) if arrf.size else 0.0
            peak = float(_np.abs(arrf).max()) if arrf.size else 0.0
            return {'duration': duration, 'rms': rms, 'peak': peak, 'framerate': fr}
    except Exception:
        return None


def split_audio(input_path: str, out_dir: str, chunk_seconds: int = 600) -> List[str]:
    """Split audio into chunks using ffmpeg segmenter. Returns list of chunk paths."""
    ffmpeg = ensure_ffmpeg()
    os.makedirs(out_dir, exist_ok=True)
    base = Path(input_path).stem
    out_pattern = os.path.join(out_dir, f"{base}_%04d.wav")
    cmd = [ffmpeg, '-y', '-i', input_path, '-vn', '-ac', '1', '-ar', '16000', '-f', 'segment', '-segment_time', str(chunk_seconds), '-reset_timestamps', '1', out_pattern]
    subprocess.run(cmd, check=True)
    # collect files
    files = sorted([str(p) for p in Path(out_dir).glob(f"{base}_*.wav")])
    return files


def transcribe_with_whisper(chunk_paths: List[str]) -> List[str]:
    """Transcribe each audio chunk and return a list of per-chunk transcripts."""
    model = get_whisper_model()
    chunk_texts: List[str] = []

    if model and getattr(model, '__class__', None) is not None and model.__class__.__name__ == 'WhisperModel':
        # faster-whisper model
        for idx, p in enumerate(chunk_paths):
            try:
                print(f"Processing chunk {idx + 1}/{len(chunk_paths)}: {p}")
                res_iter = model.transcribe(p, language='zh', task='transcribe', beam_size=5)
                items = list(res_iter)
                text = _extract_text_from_fw_result(items)
                chunk_texts.append(f"[Chunk {idx + 1}/{len(chunk_paths)}]\n[faster-whisper]\n{text}")
            except Exception as e:
                print(f"Error processing chunk {idx + 1}: {e}")
        return chunk_texts

    # Fallback to openai/whisper
    try:
        import whisper
        device_for_whisper = 'cuda' if TORCH_CUDA else 'cpu'
        model_w = whisper.load_model('medium', device=device_for_whisper)
        for idx, p in enumerate(chunk_paths):
            try:
                print(f"Processing chunk {idx + 1}/{len(chunk_paths)}: {p}")
                r = model_w.transcribe(p)
                text = r.get('text', '')
                chunk_texts.append(f"[Chunk {idx + 1}/{len(chunk_paths)}]\n[openai-whisper]\n{text}")
            except Exception as e:
                print(f"Error processing chunk {idx + 1}: {e}")
        return chunk_texts
    except Exception as e:
        print(f"whisper fallback error: {e}")
        raise RuntimeError('No whisper backend available. Install faster-whisper or openai-whisper.') from e


### Model singleton logic for faster-whisper with fallback options
_GLOBAL_FW_MODEL: Optional[object] = None
_GLOBAL_FW_FAILED: bool = False


def get_whisper_model(model_size: str = 'medium') -> Optional[object]:
    """Return a cached faster-whisper WhisperModel instance or None if unavailable.
    Tries multiple compute types if the first attempt fails.
    """
    global _GLOBAL_FW_MODEL, _GLOBAL_FW_FAILED
    if _GLOBAL_FW_FAILED:
        return None
    if _GLOBAL_FW_MODEL is not None:
        return _GLOBAL_FW_MODEL

    try:
        from faster_whisper import WhisperModel
    except Exception as e:
        print(f'get_whisper_model: faster_whisper import failed: {e}')
        _GLOBAL_FW_FAILED = True
        return None

    device = 'cuda' if TORCH_CUDA else 'cpu'
    compute_types = ['float16', 'float32'] if device == 'cuda' else ['float32', 'int8_float16', 'int8']
    print(f'Initializing faster-whisper on device={device} with compute types={compute_types}')

    for compute in compute_types:
        try:
            model = WhisperModel(model_size, device=device, compute_type=compute)
            setattr(model, '_fw_compute_type', compute)
            setattr(model, '_fw_device', device)
            _GLOBAL_FW_MODEL = model
            print(f'Model initialized: device={device}, compute_type={compute}')
            return model
        except Exception as e:
            print(f'Failed to initialize model with compute_type={compute}: {e}')

    print('All attempts to initialize faster-whisper failed.')
    _GLOBAL_FW_FAILED = True
    return None


def _extract_text_from_fw_result(result) -> str:
    """Normalize various faster-whisper transcribe return shapes into a single text string.
    The transcribe() call may return generators, nested results, or objects with `.text` or `.segments`.
    This helper iterates safely and concatenates any found `.text` fields.
    """
    texts = []

    def extract_from_item(item):
        # None
        if item is None:
            return []
        # strings
        if isinstance(item, (str, bytes)):
            return [str(item)]
        # segment-like object with .text
        if hasattr(item, 'text'):
            try:
                return [str(item.text)]
            except Exception:
                return [str(getattr(item, 'text', ''))]
        # object with .segments attribute
        if hasattr(item, 'segments'):
            out = []
            try:
                for seg in item.segments:
                    if hasattr(seg, 'text'):
                        out.append(str(seg.text))
                    else:
                        out.append(str(seg))
            except Exception:
                pass
            return out
        # If item is iterable (generator/tuple/list), iterate and recurse
        try:
            # avoid treating dict like iterable of keys
            if isinstance(item, dict):
                return [str(item)]
            # Special-case: faster-whisper often returns (generator, TranscriptionInfo)
            # Detect that pattern and iterate the generator to extract segments
            if isinstance(item, (tuple, list)) and len(item) >= 1:
                # if first element is a generator-like object and second looks like TranscriptionInfo
                first = item[0]
                second = item[1] if len(item) > 1 else None
                is_gen = hasattr(first, '__next__') or (hasattr(first, '__iter__') and not isinstance(first, (str, bytes, list, tuple, dict)))
                looks_like_info = False
                if second is not None:
                    if hasattr(second, 'language') or hasattr(second, 'duration'):
                        looks_like_info = True
                if is_gen and looks_like_info:
                    out = []
                    try:
                        for seg in first:
                            out.extend(extract_from_item(seg))
                    except Exception:
                        pass
                    return out
            iter(item)
            out = []
            for sub in item:
                # prevent infinite recursion on self-referential iterators
                if sub is item:
                    continue
                out.extend(extract_from_item(sub))
            return out
        except Exception:
            pass
        # Fallback
        try:
            return [str(item)]
        except Exception:
            return []

    # start extraction
    try:
        texts = extract_from_item(result)
    except Exception:
        try:
            if hasattr(result, 'text'):
                return str(result.text)
        except Exception:
            pass
        return ''

    # join segments with spaces to avoid concatenated words
    return ' '.join([t for t in texts if t is not None and len(str(t).strip()) > 0])


def refine_with_gemini(text: str, api_key: str, model: str = 'text-bison-001') -> str:
    """Attempt to call Gemini via google.generativeai if present, otherwise try REST fallback.
    This function will try to 'clean up' / punctuate the transcript.
    """
    if not api_key:
        raise ValueError('No Gemini API key provided')

    # Try python library first
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        # Chunk-level prompt: keep it short and focused to avoid hitting prompt limits
        prompt = f"Punctuate and clean the following transcript chunk. Preserve content and meaning. Return only the cleaned transcript.\n\nChunk:\n{text}"
        response = genai.generate(model=model, prompt=prompt)
        # response structure may vary depending on library version
        if hasattr(response, 'text'):
            return response.text
        # some versions return dict-like
        try:
            return str(response)
        except Exception:
            return ''
    except Exception:
        pass

    # REST fallback (best-effort). Uses Google Generative Language HTTP endpoint.
    import requests
    url = f'https://generativelanguage.googleapis.com/v1beta2/models/{model}:generate'
    headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}
    payload = {
        'prompt': {
            'text': f'Punctuate and clean the following transcript chunk. Preserve content and meaning. Return only the cleaned transcript.\n\nChunk:\n{text}'
        },
        'temperature': 0.0
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    j = resp.json()
    # best-effort extraction
    if 'candidates' in j and len(j['candidates']) > 0:
        return j['candidates'][0].get('output', j['candidates'][0].get('content', ''))
    return j


def process_file(input_file: str, output_dir: str, chunk_seconds: int, api_key: str, gemini_model: str, refine: bool):
    # persistent chunk dir inside output_dir so we don't re-split on retries
    base = Path(input_file).stem
    chunks_dir = os.path.join(output_dir, 'chunks', base)
    os.makedirs(chunks_dir, exist_ok=True)

    # If chunks already exist, reuse them
    existing = sorted([str(p) for p in Path(chunks_dir).glob(f"{base}_*.wav")])
    if existing:
        print(f'Using existing {len(existing)} chunks in {chunks_dir}')
        chunks = existing
    else:
        print('Splitting audio...')
        chunks = split_audio(input_file, chunks_dir, chunk_seconds=chunk_seconds)
        print(f'Created {len(chunks)} chunks.')

    print('Processing chunks sequentially; each chunk will be transcribed and optionally refined one-by-one.')

    os.makedirs(output_dir, exist_ok=True)
    out_text_path = os.path.join(output_dir, base + '.txt')

    # create per-chunk transcript folders
    raw_dir = os.path.join(output_dir, 'chunk_text_raw', base)
    refined_dir = os.path.join(output_dir, 'chunk_text_refined', base)
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(refined_dir, exist_ok=True)

    # Initialize model lazily when first needed
    fw_model = None
    # Also attempt to load openai-whisper in parallel (optional)
    model_w = None
    device_for_whisper = 'cpu'
    try:
        import whisper
        try:
            device_for_whisper = 'cuda' if TORCH_CUDA else 'cpu'
        except Exception:
            device_for_whisper = 'cpu'
        try:
            model_w = whisper.load_model('medium', device=device_for_whisper)
            print('Loaded openai-whisper model on device:', device_for_whisper)
        except Exception as e:
            print('Failed to load openai-whisper model:', e)
            model_w = None
    except Exception:
        model_w = None

    try:
        with open(out_text_path, 'w', encoding='utf-8') as out_f:
            for idx, chunk_path in enumerate(chunks):
                chunk_name = Path(chunk_path).stem
                raw_txt_path = os.path.join(raw_dir, chunk_name + '.txt')
                refined_txt_path = os.path.join(refined_dir, chunk_name + '.txt')

                # If refined exists, load and append directly
                if os.path.exists(refined_txt_path):
                    print(f'Skipping chunk {idx+1}: refined exists')
                    with open(refined_txt_path, 'r', encoding='utf-8') as rf:
                        chunk_text = rf.read()
                    header = f"\n[Chunk {idx+1}/{len(chunks)}]\n"
                    out_f.write(header)
                    out_f.write(chunk_text + '\n')
                    out_f.flush()
                    try:
                        os.fsync(out_f.fileno())
                    except Exception:
                        pass
                    continue

                # For robustness: always produce per-model raw transcriptions (faster-whisper and openai-whisper when available)
                print(f'Transcribing chunk {idx+1}/{len(chunks)}: {chunk_path}')
                # ensure fw_model initialized
                if fw_model is None:
                    fw_model = get_whisper_model()
                    if fw_model is not None:
                        print('Using faster-whisper model:', getattr(fw_model, '__class__', None))
                        try:
                            print('faster-whisper device:', getattr(fw_model, '_fw_device', 'unknown'))
                            print('faster-whisper compute_type:', getattr(fw_model, '_fw_compute_type', 'unknown'))
                        except Exception:
                            pass
                        try:
                            if TORCH_AVAILABLE and TORCH_CUDA:
                                print('GPU name:', _torch.cuda.get_device_name(0))
                        except Exception:
                            pass
                    # Lazy init of faster-whisper model
                    if fw_model is None:
                        fw_model = get_whisper_model()
                        if fw_model is not None:
                            print('Using faster-whisper model:', getattr(fw_model, '__class__', None))
                            try:
                                print('faster-whisper device:', getattr(fw_model, '_fw_device', 'unknown'))
                                print('faster-whisper compute_type:', getattr(fw_model, '_fw_compute_type', 'unknown'))
                            except Exception:
                                pass
                            try:
                                if TORCH_AVAILABLE and TORCH_CUDA:
                                    print('GPU name:', _torch.cuda.get_device_name(0))
                            except Exception:
                                pass

                # Try faster-whisper if available
                # run faster-whisper if available
                fw_text = ''
                if fw_model and getattr(fw_model, '__class__', None) is not None and fw_model.__class__.__name__ == 'WhisperModel':
                    try:
                        # compute simple wav stats for debugging
                        stats = compute_wav_stats(chunk_path)
                        if stats is not None:
                            print(f'Chunk {idx+1} WAV stats: duration={stats["duration"]:.2f}s rms={stats["rms"]:.6f} peak={stats["peak"]:.6f} fr={stats["framerate"]}')
                    except Exception:
                        pass
                    try:
                        # log GPU memory before transcribing this chunk
                        try:
                            if TORCH_AVAILABLE and TORCH_CUDA:
                                print(f'Before chunk {idx+1}: torch.cuda.memory_reserved={_torch.cuda.memory_reserved()}, memory_allocated={_torch.cuda.memory_allocated()}')
                        except Exception:
                            pass
                        try:
                            res_iter = fw_model.transcribe(chunk_path, language='zh', task='transcribe', beam_size=5)
                        except TypeError:
                            res_iter = fw_model.transcribe(chunk_path)
                        try:
                            items = list(res_iter)
                        except Exception:
                            items = [res_iter]
                        print(f'faster-whisper returned {len(items)} items for chunk {chunk_path}')
                        # print all segment texts for debugging
                        try:
                            for it in items:
                                if hasattr(it, 'text'):
                                    print('SEG:', getattr(it, 'text'))
                                elif hasattr(it, 'segments'):
                                    for s in it.segments:
                                        print('SEG:', getattr(s, 'text', None))
                                else:
                                    print('SEG-RAW:', str(it)[:200])
                        except Exception:
                            pass
                        try:
                            if len(items) > 0:
                                first = items[0]
                                if hasattr(first, 'text'):
                                    print('sample first.text:', getattr(first, 'text'))
                                elif hasattr(first, 'segments') and len(first.segments) > 0:
                                    print('sample first.segments[0].text:', getattr(first.segments[0], 'text', None))
                        except Exception:
                            pass
                        fw_text = _extract_text_from_fw_result(items)
                        # if fw_text is empty, try a second pass with relaxed options if supported
                        if not fw_text.strip():
                            try:
                                print('faster-whisper returned empty; retrying without suppress_blank if supported')
                                try:
                                    res_iter2 = fw_model.transcribe(chunk_path, language='zh', task='transcribe', suppress_blank=False, no_speech_threshold=0.3)
                                except TypeError:
                                    res_iter2 = fw_model.transcribe(chunk_path)
                                try:
                                    items2 = list(res_iter2)
                                except Exception:
                                    items2 = [res_iter2]
                                print(f'Retry returned {len(items2)} items')
                                print('Retry sample:', getattr(items2[0], 'text', str(items2[0])[:200]) if len(items2) else 'none')
                                fw_text = _extract_text_from_fw_result(items2)
                            except Exception:
                                pass
                    except Exception as e:
                        print(f'Error transcribing with faster-whisper for {chunk_path}: {e}')
                        traceback.print_exc()
                        fw_text = ''
                else:
                    fw_text = ''
                # run openai-whisper if available
                w_text = ''
                if model_w is not None:
                    try:
                        try:
                            r = model_w.transcribe(chunk_path, language='zh')
                        except TypeError:
                            r = model_w.transcribe(chunk_path)
                        w_text = r.get('text', '')
                        print(f'openai-whisper produced length {len(w_text)} for chunk {idx+1}')
                    except Exception as e:
                        print(f'Error transcribing with openai-whisper for {chunk_path}: {e}')
                        traceback.print_exc()
                        w_text = ''
                    # log GPU memory after transcription
                    try:
                        if TORCH_AVAILABLE and TORCH_CUDA:
                            print(f'After chunk {idx+1}: torch.cuda.memory_reserved={_torch.cuda.memory_reserved()}, memory_allocated={_torch.cuda.memory_allocated()}')
                    except Exception:
                        pass
                    except Exception as e:
                        print(f'Error transcribing with faster-whisper for {chunk_path}: {e}')
                        traceback.print_exc()
                # persist per-model raw transcripts (overwrite to ensure latest)
                try:
                    fw_raw_path = os.path.join(raw_dir, chunk_name + '.fw.txt')
                    with open(fw_raw_path, 'w', encoding='utf-8') as wf:
                        wf.write(fw_text)
                    print(f'Wrote faster-whisper raw transcript: {fw_raw_path} (len={len(fw_text)})')
                except Exception as e:
                    print('Warning: failed to write faster-whisper raw transcript:', e)
                try:
                    w_raw_path = os.path.join(raw_dir, chunk_name + '.w.txt')
                    with open(w_raw_path, 'w', encoding='utf-8') as wf:
                        wf.write(w_text)
                    print(f'Wrote openai-whisper raw transcript: {w_raw_path} (len={len(w_text)})')
                except Exception as e:
                    print('Warning: failed to write openai-whisper raw transcript:', e)

                # choose which text to use for refinement: prefer faster-whisper if not empty
                chunk_text = fw_text.strip() or w_text.strip() or ''
                # if still empty, dump a short debug clip for offline inspection
                if not chunk_text.strip():
                    try:
                        dbg_clip = os.path.join(raw_dir, chunk_name + '.debug.wav')
                        # use ffmpeg to extract first 10s
                        ff = ensure_ffmpeg()
                        subprocess.run([ff, '-y', '-i', chunk_path, '-ss', '0', '-t', '10', '-ac', '1', '-ar', '16000', dbg_clip], check=True)
                        print(f'Wrote debug clip for chunk {idx+1}: {dbg_clip}')
                    except Exception as e:
                        print('Failed to write debug clip:', e)

                # persist selected/raw combined transcript for compatibility (previous single-file raw_txt_path)
                try:
                    print(f'Chunk {idx+1} selected text length: {len(chunk_text)}')
                    try:
                        from opencc import OpenCC
                        try:
                            conv = OpenCC('s2t')
                            conv_text = conv.convert(chunk_text)
                            if conv_text and len(conv_text) > 0:
                                print('Converted chunk text from Simplified->Traditional using OpenCC')
                                chunk_text = conv_text
                        except Exception:
                            pass
                    except Exception:
                        pass
                    with open(raw_txt_path, 'w', encoding='utf-8') as wf:
                        wf.write(chunk_text)
                        wf.flush()
                        try:
                            os.fsync(wf.fileno())
                        except Exception:
                            pass
                    print(f'Wrote selected raw transcript: {raw_txt_path}')
                except Exception as e:
                    print(f'Warning: failed to write selected raw transcript for {chunk_path}: {e}')

                # Write per-model outputs (tagged) to the main transcript so we can inspect what each model produced
                try:
                    header = f"\n[Chunk {idx+1}/{len(chunks)}]\n"
                    out_f.write(header)
                    out_f.write('[faster-whisper]\n')
                    out_f.write(fw_text + '\n')
                    out_f.write('[openai-whisper]\n')
                    out_f.write(w_text + '\n')
                    out_f.write('[chosen]\n')
                    out_f.write(chunk_text + '\n')
                    out_f.flush()
                    try:
                        os.fsync(out_f.fileno())
                    except Exception:
                        pass
                except Exception as e:
                    print('Warning: failed to write per-model blocks to main transcript:', e)

                # Optionally refine and persist refined chunk
                if refine:
                    if os.path.exists(refined_txt_path):
                        with open(refined_txt_path, 'r', encoding='utf-8') as rf:
                            refined_text = rf.read()
                    else:
                        try:
                            refined_text = refine_with_gemini(chunk_text, api_key, model=gemini_model)
                        except Exception as e:
                            print(f'Gemini refine failed for chunk {idx+1}: {e}')
                            refined_text = chunk_text
                        # persist refined
                        try:
                            with open(refined_txt_path, 'w', encoding='utf-8') as rf:
                                rf.write(refined_text)
                                rf.flush()
                                try:
                                    os.fsync(rf.fileno())
                                except Exception:
                                    pass
                            print(f'Wrote refined transcript: {refined_txt_path}')
                        except Exception as e:
                            print(f'Warning: failed to write refined transcript for {chunk_path}: {e}')

                    # append refined
                    header = f"\n[Chunk {idx+1}/{len(chunks)}]\n"
                    out_f.write(header)
                    out_f.write(refined_text + '\n')
                    out_f.flush()
                    try:
                        os.fsync(out_f.fileno())
                    except Exception:
                        pass
                else:
                    header = f"\n[Chunk {idx+1}/{len(chunks)}]\n"
                    out_f.write(header)
                    out_f.write(chunk_text + '\n')
                    out_f.flush()
                    try:
                        os.fsync(out_f.fileno())
                    except Exception:
                        pass
    except Exception as e:
        print(f'Fatal error while processing chunks: {e}')
        traceback.print_exc()
    finally:
        print('Transcript saved to', out_text_path)
    # Do not remove chunks or per-chunk transcripts automatically; keep them for reuse on retries
    return out_text_path


def _process_wrapper(args_tuple):
    # wrapper to allow ProcessPoolExecutor to call process_file
    input_file, output_dir, chunk_seconds, api_key, gemini_model, refine = args_tuple
    return process_file(input_file, output_dir, chunk_seconds, api_key, gemini_model, refine)


def main():
    parser = argparse.ArgumentParser(description='Transcribe long audio and refine using Gemini')
    parser.add_argument('input', help='Input audio file path')
    parser.add_argument('-o', '--output', default='propAudio', help='Output folder for transcripts')
    parser.add_argument('--chunk-minutes', type=int, default=10, help='Chunk size in minutes (default 10)')
    parser.add_argument('--no-refine', action='store_true', help='Skip Gemini refine step')
    parser.add_argument('--model', default='text-bison-001', help='Gemini text model to call (default text-bison-001)')
    parser.add_argument('--key-file', default='gemini_config/gemini_key.txt', help='Path to Gemini API key file')
    parser.add_argument('--parallel-workers', type=int, default=1, help='Number of parallel files to process (default 1). Use 1 for sequential.')
    parser.add_argument('--probe-model', action='store_true', help='Probe local STT backends, print which model/device would be used, then exit')
    args = parser.parse_args()

    api_key = read_gemini_key(args.key_file)
    chunk_seconds = args.chunk_minutes * 60
    out_dir = args.output
    refined = not args.no_refine

    # If user requested a quick probe, initialize models and print info then exit
    if getattr(args, 'probe_model', False):
        print('Probing STT backends...')
        fw = get_whisper_model()
        if fw is not None:
            print('Detected faster-whisper backend')
            print('Model class:', getattr(fw, '__class__', None))
            print('Device:', getattr(fw, '_fw_device', 'unknown'))
            print('Compute type:', getattr(fw, '_fw_compute_type', 'unknown'))
        else:
            try:
                import whisper
                print('faster-whisper not available; openai-whisper is installed')
                print('openai-whisper will use device cuda if TORCH_CUDA is True:', TORCH_CUDA)
            except Exception:
                print('No local whisper backend available')
        return

    # If input is a directory, process all media files inside (batch mode)
    if os.path.isdir(args.input):
        files = [os.path.join(args.input, f) for f in os.listdir(args.input) if os.path.isfile(os.path.join(args.input, f)) and is_media_file(f)]
        files = sorted(files)
        if not files:
            print('No media files found in directory.')
            return
        print(f'Found {len(files)} files in directory. Processing...')

        parallel_workers = getattr(args, 'parallel_workers', 1)
        if parallel_workers is None:
            parallel_workers = 1

        if parallel_workers <= 1:
            for f in files:
                try:
                    print('\n=== Processing', f)
                    result = process_file(f, out_dir, chunk_seconds, api_key, args.model, refine=refined)
                    print('Done:', result)
                except Exception as e:
                    print('Error processing', f, e)
        else:
            tasks = [(f, out_dir, chunk_seconds, api_key, args.model, refined) for f in files]
            with ProcessPoolExecutor(max_workers=parallel_workers) as exe:
                futures = {exe.submit(_process_wrapper, t): t[0] for t in tasks}
                for fut in as_completed(futures):
                    src = futures[fut]
                    try:
                        res = fut.result()
                        print('Done:', res)
                    except Exception as e:
                        print('Error processing', src, e)
    else:
        result = process_file(args.input, out_dir, chunk_seconds, api_key, args.model, refine=refined)
        print('Done:', result)


if __name__ == '__main__':
    main()
