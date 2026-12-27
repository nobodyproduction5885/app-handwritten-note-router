from __future__ import annotations

from pathlib import Path
import hashlib
import os
import tempfile


def preprocess_image(source: Path, destination: Path) -> dict:
    """Create a real PNG derivative when Pillow is available; otherwise create nothing."""
    try:
        from PIL import Image, ImageEnhance, ImageOps
    except ImportError:
        return {"status": "skipped", "provider": "none", "reason": "Pillow unavailable"}
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                               dir=destination.parent)
    os.close(handle); temporary = Path(temporary_name)
    try:
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image)
            gray = ImageEnhance.Contrast(ImageOps.autocontrast(ImageOps.grayscale(image))).enhance(1.25)
            if max(gray.size) < 1800:
                scale = 1800 / max(gray.size)
                gray = gray.resize((max(1, int(gray.width * scale)), max(1, int(gray.height * scale))))
            gray.save(temporary, format="PNG", optimize=True)
        data = temporary.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("Preprocessor did not produce PNG bytes")
        os.replace(temporary, destination)
        return {"status": "processed", "provider": "Pillow", "path": str(destination),
                "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    finally:
        temporary.unlink(missing_ok=True)
