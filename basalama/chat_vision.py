"""Local attachment conversion and the external Basalt image encoder."""
import base64
import hashlib
from pathlib import Path

from serve.engine.vision import VISION_CACHE_BYTES, Vision

PROJECTORS = {"gemma4": "gemma4v", "qwen35": "qwen3vl_merger", "qwen4exp": "qwen3vl_merger"}


def vision_config(arch, path, engine, settings):
    if not path:
        return None
    if arch not in PROJECTORS:
        raise ValueError("이 모델은 단독 이미지 입력을 지원하지 않습니다.")
    device = settings.get("mmproj-device", "cuda")
    mode = settings.get("mmproj-load-mode", "sequential")
    if arch == "gemma4" and device == "cpu":
        raise ValueError("Gemma 4 이미지 인코더는 CUDA만 지원합니다.")
    threads = settings.get("mmproj-threads")
    if device not in ("cpu", "cuda") or mode not in ("sequential", "resident"):
        raise ValueError("지원하지 않는 이미지 장치 또는 적재 방식입니다.")
    if threads is not None and (device != "cpu" or type(threads) is not int or not 1 <= threads <= 256):
        raise ValueError("이미지 스레드는 CPU에서만 1~256으로 지정할 수 있습니다.")
    if not engine:
        raise ValueError("Basalt 실행 파일이 없습니다.")
    binary = engine.with_name("basalt-vision" + engine.suffix)
    return dict(vision_bin=str(binary), model=str(path), gpu=device == "cuda", threads=threads,
                pooled=arch == "gemma4", resident=mode == "resident")


def has_images(messages):
    return any(m.get("images") or (isinstance(m.get("content"), list) and any(
        isinstance(p, dict) and p.get("type") in ("image_url", "input_image", "image", "video_url", "input_video", "video")
        for p in m["content"])) for m in messages)


def image_parts(messages, arch):
    start, pad, end = (("<|image>", "<|image|>", "<image|>") if arch == "gemma4"
                       else ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"))
    images = []

    def marker(value):
        if arch not in PROJECTORS:
            raise ValueError("이 모델은 단독 이미지 입력을 지원하지 않습니다.")
        if isinstance(value, dict):
            value = value.get("url")
        if not isinstance(value, str):
            raise ValueError("이미지 첨부 형식이 잘못되었습니다.")
        if value.startswith("data:image/") and ";base64," in value:
            value = value.split(";base64,", 1)[1]
        try:
            data = base64.b64decode(value, validate=True)
        except ValueError:
            raise ValueError("로컬 이미지 첨부 또는 base64 이미지가 필요합니다.") from None
        if not data or len(data) > 32 << 20:
            raise ValueError("빈 이미지이거나 32 MiB를 초과했습니다.")
        images.append(Vision.normalize(data))
        return start + pad + end

    clean = []
    for msg in messages:
        parts = [marker(v) for v in msg.get("images") or []]
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("Message content parts must be objects.")
                if part.get("type") in ("video_url", "input_video", "video"):
                    raise ValueError("이 모델의 채팅 경로는 동영상을 지원하지 않습니다.")
                if part.get("type") in ("image_url", "input_image", "image"):
                    parts.append(marker(part.get("image_url") or part.get("image")))
                elif part.get("type") in ("text", "input_text"):
                    parts.append(part.get("text", ""))
        else:
            parts.append(content or "")
        clean.append({**msg, "content": "".join(parts), "images": []})
    return clean, images, start, pad


def expand_rows(tok, ids, counts, start, pad):
    begin, row = (tok.encode(tag, parse_special=True) for tag in (start, pad))
    if len(begin) != 1 or len(row) != 1:
        raise ValueError("모델 토크나이저에 이미지 토큰이 없습니다.")
    result, index = [], 0
    for i, token in enumerate(ids):
        if token != row[0]:
            result.append(token)
        elif i and ids[i-1] == begin[0] and index < len(counts) and counts[index] > 0:
            result.extend([token] * counts[index])
            index += 1
        else:
            raise ValueError("이미지 토큰과 첨부가 일치하지 않습니다.")
    if index != len(counts):
        raise ValueError("채팅 템플릿이 이미지 위치를 보존하지 않았습니다.")
    return result


def configured_vision(session, entry):
    if entry.get("arch") not in PROJECTORS:
        return None
    from .modules import validate_selection
    settings = session.saved_settings_getter(entry["id"]) if callable(session.saved_settings_getter) else {}
    selection = session.module_selections.get(entry["id"], {}).get("mmproj-module", settings.get("mmproj-module"))
    selected = validate_selection(session.catalog, entry, {"mmproj-module": selection})
    return vision_config(entry["arch"], selected.get("mmproj", {}).get("path"),
                         session.config.default_engine_exe, settings)


class SequentialVisionCache:
    """Retain bounded embeddings while the sequential encoder is offline."""

    def __init__(self):
        self.encoder = self.identity = None

    def use(self, cfg):
        stat = [Path(cfg[key]).stat() for key in ("model", "vision_bin")]
        identity = cfg, tuple((item.st_mtime_ns, item.st_size) for item in stat)
        if identity != self.identity:
            self.close()
            self.encoder = Vision(cfg, start=False)
            self.identity = identity
        return self.encoder

    def close(self):
        encoder, self.encoder, self.identity = self.encoder, None, None
        if encoder is not None:
            encoder.close()


def _image_keys(images):
    return [hashlib.sha256(image).hexdigest()[:32] for image in images]


def _encode_cached(session, encoder, images, *, sequential):
    keys = _image_keys(images)
    with encoder.lock:
        hits = {key for key in keys if encoder._read_verified(key) is not None}
    if all(key in hits for key in keys):
        return (*encoder.encode(images), hits)
    if not sequential:
        if not encoder.alive():
            encoder.restart()
        return (*encoder.encode(images), hits)
    session.unload()
    try:
        encoder.restart()
        return (*encoder.encode(images), hits)
    finally:
        encoder.unload()


def vision_cache_status(session, *, clear=False):
    cache = getattr(session, "api_vision_cache", None)
    encoders = [encoder for encoder in (session._vision, cache.encoder if cache else None)
                if encoder is not None]
    counts = {"entries": 0, "used_bytes": 0,
              "limit_bytes": VISION_CACHE_BYTES * max(1, len(encoders))}
    for encoder in encoders:
        with encoder.lock:
            if clear:
                for key in list(encoder.cache):
                    if key not in encoder.pinned:
                        encoder._forget(key)
            counts["entries"] += len(encoder.cache)
            counts["used_bytes"] += encoder.cache_bytes
    return {"basalt": counts}


def preencode(session, entry, cfg, images, stack, *, load_model):
    if cfg["resident"]:
        if load_model:
            session.load(entry["id"])
        if (session.state is None or session.state.model_id != entry["id"]
                or session._vision is None or session._vision_config != cfg):
            raise ValueError("Resident image pre-encoding requires the selected model to be loaded.")
        encoder = session._vision
    else:
        encoder = session.api_vision_cache.use(cfg)
    path, counts, hits = _encode_cached(session, encoder, images, sequential=not cfg["resident"])
    stack.callback(path.unlink, missing_ok=True)
    if len(counts) != len(images):
        raise ValueError("Image and embedding counts differ.")
    if load_model and not cfg["resident"]:
        session.load(entry["id"])
    keys = _image_keys(images)
    stats = vision_cache_status(session)["basalt"]
    with encoder.lock:
        encoded_bytes = sum(encoder.cache[key][2] for key in set(keys) - hits if key in encoder.cache)
    return {"engine": "basalt", "total": len(images), "unique_encoded": len(set(keys) - hits),
            "cached": sum(key in hits for key in keys), "encoded_bytes": encoded_bytes,
            "cache_entries": stats["entries"], "cache_used_bytes": stats["used_bytes"],
            "cache_limit_bytes": stats["limit_bytes"],
            "model_loaded": bool(session.state and session.state.model_id == entry["id"])}


def encode_request(session, messages, stack, *, cold=None):
    if cold:
        model, context = cold
        entry = session.catalog.get(model)
        if not entry or entry["arch"] not in PROJECTORS:
            raise ValueError("이 모델은 단독 이미지 입력을 지원하지 않습니다.")
        arch = entry["arch"]
        cfg = configured_vision(session, entry)
        if cfg and cfg["resident"]:
            raise ValueError("이미지 적재 방식이 변경되었습니다. 다시 보내세요.")
        options = {"context": context}
    else:
        cfg = session._vision_config
        arch = session.state.arch
    clean, images, start, pad = image_parts(messages, arch)
    if not cfg:
        raise ValueError("이미지 입력에는 지원 모델과 등록된 이미지 모듈이 필요합니다.")
    if not images:
        raise ValueError("이미지 첨부가 비어 있습니다.")
    reload_body = False
    if cfg["resident"]:
        encoder = session._vision
        if not encoder.alive():
            encoder.restart()
        path, counts = encoder.encode(images)
    else:
        # Keep request files alive until the native stream has drained.
        if not cold:
            model, options = session.state.model_id, session._load_options
        cache = getattr(session, "api_vision_cache", None)
        if cache is None:
            session.unload()
            encoder = Vision(cfg)
            stack.callback(encoder.close)
            path, counts = encoder.encode(images)
            encoder.unload()
            reload_body = True
        else:
            encoder = cache.use(cfg)
            path, counts, hits = _encode_cached(session, encoder, images, sequential=True)
            reload_body = cold or bool(set(_image_keys(images)) - hits)
    stack.callback(path.unlink, missing_ok=True)
    if len(counts) != len(images) or any(c.isspace() for c in str(path)):
        raise ValueError("이미지 임베딩 파일 또는 이미지 수가 잘못되었습니다.")
    if reload_body:
        session.load(model, **options)
        if cfg != session._vision_config:
            raise ValueError("이미지 처리 중 모델 설정이 변경되었습니다. 다시 보내세요.")
    return clean, path, counts, start, pad


def encode_muse_media(session, messages, stack):
    """Encode local attachments with the loaded Muse tower and concatenate native records in prompt order."""
    import queue
    import secrets
    import shutil
    import tempfile
    from serve.engine.vision import video_rows
    from serve.models.museglimmer import IMAGE_START, IMAGE_PAD, IMAGE_END, video_text

    root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="muse-")))
    if any(c.isspace() for c in str(root)):
        raise ValueError("Muse 미디어 임시 경로에는 공백을 사용할 수 없습니다.")
    records = root / "media.bin"
    media = []
    total_rows = 0

    def marker(value, video=False):
        nonlocal total_rows
        if isinstance(value, dict):
            value = value.get("url")
        if not isinstance(value, str):
            raise ValueError("Muse 미디어에는 base64 데이터가 필요합니다.")
        if value.startswith("data:") and ";base64," in value:
            value = value.split(";base64,", 1)[1]
        data = base64.b64decode(value, validate=True)
        if not data or len(data) > 32 << 20:
            raise ValueError("빈 미디어이거나 32 MiB를 초과했습니다.")
        source, dest = root / ("clip.mp4" if video else "picture.png"), root / "rows.bin"
        source.write_bytes(data if video else Vision.normalize(data))
        proc = session._proc
        proc.stdin.write(f"{'ENCV' if video else 'ENC'} {source} {dest}\n")
        proc.stdin.flush()
        try:
            reply = session._messages.get(timeout=300)
        except queue.Empty:
            session.unload()
            raise RuntimeError("Muse 미디어 인코딩 시간 초과") from None
        if not reply.startswith("ENC OK "):
            raise ValueError(f"Muse 미디어 인코딩 실패: {reply}")
        if video:
            info = video_rows(reply[4:])
            if info.groups != len(info.times) or info.rows <= 0:
                raise ValueError("Muse 동영상 프레임 수가 일치하지 않습니다.")
            rows = info.groups * info.rows
        else:
            rows = int(reply.split()[2])
        total_rows += rows
        if rows <= 0 or total_rows >= session.state.context:
            raise ValueError("Muse 미디어가 컨텍스트를 초과했습니다.")
        expansion = video_text(info.times, info.rows) if video else IMAGE_START + IMAGE_PAD * rows + IMAGE_END
        key = "MUSE" + secrets.token_hex(16)
        media.append((key, expansion))
        with records.open("ab") as target, dest.open("rb") as src:
            shutil.copyfileobj(src, target)
        return key

    clean = []
    for msg in messages:
        parts = [marker(v) for v in msg.get("images") or []]
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind in ("image_url", "input_image", "image"):
                    parts.append(marker(part.get("image_url") or part.get("image")))
                elif kind in ("video_url", "input_video", "video"):
                    parts.append(marker(part.get("video_url") or part.get("video"), True))
                elif kind in ("text", "input_text"):
                    parts.append(part.get("text", ""))
                else:
                    raise ValueError("지원하지 않는 Muse 미디어 형식입니다.")
        else:
            parts.append(content or "")
        clean.append({**msg, "content": "".join(parts), "images": []})
    return clean, records, media
