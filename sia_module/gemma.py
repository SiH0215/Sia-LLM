from contextlib import contextmanager
import json
from pathlib import Path
from shutil import copyfileobj
import socket
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
GEMMA_DIR = ROOT / "gemma"
MODEL_DIR = GEMMA_DIR / "models"
SERVER = ROOT / ".cache" / "llama.cpp-b12977" / "llama-server.exe"
CONTEXT_SIZE = 4096


class GemmaConnectionError(ConnectionError):
    pass


def request_json(url, endpoint, payload):
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    request = Request(
        url + endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=180) as response:
            return json.load(response)
    except HTTPError as error:
        with error:
            try:
                detail = json.load(error)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                detail = error.reason
        raise RuntimeError(f"Gemma HTTP {error.code}. {str(detail)[:300]}") from error
    except ConnectionError as error:
        raise GemmaConnectionError(str(error)) from error
    except URLError as error:
        if isinstance(error.reason, ConnectionError):
            raise GemmaConnectionError(str(error.reason)) from error
        raise


def prompt_token_count(url, messages):
    rendered = request_json(url, "/apply-template", {"messages": messages})["prompt"]
    return len(request_json(url, "/tokenize", {"content": rendered})["tokens"])


def complete(url, messages, **options):
    result = request_json(url, "/v1/chat/completions", {"messages": messages, **options})
    return result["choices"][0]["message"]["content"]


def warm_up(url, messages):
    complete(url, messages, max_tokens=1, temperature=0, cache_prompt=True)


@contextmanager
def gemma_server(*, use_lora=False, stop_event=None, save_error_log=True):
    adapter = GEMMA_DIR / "sia-curated-50-lora" / "adapter.gguf"
    if use_lora and not adapter.is_file():
        raise FileNotFoundError(f"Gemma LoRA GGUF is missing: {adapter}")
    lora_options = ["--lora", str(adapter)] if use_lora else []
    if not SERVER.is_file():
        raise FileNotFoundError(f"llama.cpp 실행기를 찾지 못했습니다. {SERVER}")
    model = next((p for p in sorted(MODEL_DIR.rglob("*.gguf"))
                  if "mmproj" not in p.name.lower()), None)
    if model is None:
        raise FileNotFoundError(f"Gemma GGUF를 찾지 못했습니다. {MODEL_DIR}")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as log, subprocess.Popen([
        str(SERVER), "--model", str(model), "--host", "127.0.0.1",
        "--port", str(port), "--ctx-size", str(CONTEXT_SIZE), "--batch-size", "128",
        "--ubatch-size", "64", "--threads", "6", "--parallel", "1",
        "--device", "Vulkan1", "--gpu-layers", "auto", "--reasoning", "off", "--no-webui", *lora_options,
    ], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW) as process:
        try:
            deadline = time.monotonic() + 180
            while process.poll() is None and time.monotonic() < deadline:
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError()
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except (URLError, OSError):
                    pass
                if stop_event is None:
                    time.sleep(0.25)
                else:
                    stop_event.wait(0.25)
            else:
                raise RuntimeError(f"Gemma 서버가 준비되지 않았습니다. 종료 코드 {process.poll()}")
            yield url
        except InterruptedError:
            raise
        except (RuntimeError, OSError, ValueError, KeyError) as error:
            log.seek(max(0, log.seek(0, 2) - 4000))
            details = log.read().decode("utf-8", errors="replace").strip()
            log_path = SERVER.parent / "last-server-error.log"
            if save_error_log:
                try:
                    log.seek(0)
                    with log_path.open("wb") as output:
                        copyfileobj(log, output)
                except OSError:
                    pass
            if isinstance(error, GemmaConnectionError):
                code = process.poll()
                entries = [line.strip() for line in details.splitlines() if " E " in line or "error:" in line.lower()]
                summary = "Gemma 연결이 끊겼습니다."
                if code is not None:
                    summary += f" (종료 코드 {code})"
                if entries:
                    summary += " " + entries[-1][:180]
                raise RuntimeError(f"{summary}\n{error}\n{details}") from error
            raise RuntimeError(f"{error}\n{details}") from error
        finally:
            if process.poll() is None:
                process.terminate()
